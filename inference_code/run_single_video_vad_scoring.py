from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from data_contract import input_sha256, infer_video_dir, load_records, validate_samples, resume_results, qa_result_complete

from utils import (
    DEFAULT_MODEL_KEY,
    build_default_paths,
    build_single_video_conversation,
    create_inference_runtime,
    get_model_spec,
    prepare_generation_inputs,
)


CHECKPOINT_EVERY_SAMPLES = 10
MODEL_KEY = DEFAULT_MODEL_KEY
MODEL_PATH = get_model_spec(MODEL_KEY).default_model_path

TASK_DEFAULT_PATHS = {
    "evoked": build_default_paths(
        "evoked_merged_gt_fixed.json",
        "single_video_vad_evoked_output.json",
        video_subdir="videos/evoked",
    ),
    "expressed": build_default_paths(
        "expressed_merged_gt_fixed.json",
        "single_video_vad_expressed_output.json",
        video_subdir="videos/expressed",
    ),
}

DIMENSION_DEFINITIONS = {
    "valence": {
        "evoked": "Valence measures how pleasant, positive, or enjoyable the viewer's emotional response is. Low valence means unpleasant or negative. High valence means pleasant or positive.",
        "expressed": "Valence measures how pleasant, positive, or enjoyable the emotion expressed in the clip appears. Low valence means unpleasant or negative. High valence means pleasant or positive.",
    },
    "arousal": {
        "evoked": "Arousal measures how activated, stimulated, or excited the viewer's emotional response is. Low arousal means calm or quiet. High arousal means activated, excited, tense, or highly stimulated.",
        "expressed": "Arousal measures how activated, stimulated, or excited the expressed emotion appears. Low arousal means calm or quiet. High arousal means activated, excited, tense, or highly stimulated.",
    },
    "dominance": {
        "evoked": "Dominance measures how much the viewer feels in control, empowered, or influential in the emotional experience. Low dominance means passive or overwhelmed. High dominance means empowered or in control.",
        "expressed": "Dominance measures how dominant, controlling, empowered, or submissive the expressed emotion appears. Low dominance means passive or overwhelmed. High dominance means empowered or in control.",
    },
}


def _get_tokenizer_from_processor(processor):
    if hasattr(processor, "tokenizer"):
        return processor.tokenizer
    return processor


def resolve_score_token_map(tokenizer) -> dict[str, list[int]]:
    score_token_map: dict[str, list[int]] = {}
    for score in range(1, 10):
        variants = [str(score), f" {score}", f"\n{score}"]
        token_ids: list[int] = []
        for variant in variants:
            encoded = tokenizer(variant, add_special_tokens=False).input_ids
            if len(encoded) == 1 and encoded[0] not in token_ids:
                token_ids.append(encoded[0])
        if not token_ids:
            raise ValueError(f"Could not resolve a single-token candidate for score {score}")
        score_token_map[str(score)] = token_ids
    return score_token_map


def create_vad_inference_runtime(model_path: str, model_key: str) -> dict[str, Any]:
    runtime = create_inference_runtime(model_path, model_key=model_key)
    tokenizer = _get_tokenizer_from_processor(runtime["processor"])
    runtime["score_token_map"] = resolve_score_token_map(tokenizer)
    return runtime


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-video VAD scoring from logits.")
    parser.add_argument("--dry-run", action="store_true", help="Validate selected records and video paths without loading the model or writing predictions.")
    parser.add_argument("--task", choices=("evoked", "expressed"), required=True)
    parser.add_argument("--input-json", default=None)
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--model-key", default=MODEL_KEY)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sample-id", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def resolve_runtime_paths(args: argparse.Namespace) -> dict[str, Path]:
    defaults = TASK_DEFAULT_PATHS[args.task]
    return {
        "input_json": Path(args.input_json or defaults["input_json"]),
        "video_dir": Path(args.video_dir) if args.video_dir else infer_video_dir(Path(args.input_json or defaults["input_json"]), args.task),
        "output_json": Path(args.output_json or defaults["output_json"]),
    }


def format_eta(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def estimate_remaining_seconds(start_time: float, completed_items: int, total_items: int, current_time: float) -> float:
    if completed_items <= 0:
        return 0.0
    elapsed = max(0.0, current_time - start_time)
    return (elapsed / completed_items) * max(0, total_items - completed_items)


def build_dimension_prompt(sample: dict[str, Any], task: str, dimension: str) -> str:
    transcript = (sample.get("transcript") or "").strip() or "[Empty transcript / no reliable transcript available]"
    task_line = "emotion EVOKED in the viewer" if task == "evoked" else "emotion EXPRESSED in the clip"
    return (
        f"You are evaluating a single audio-video clip.\n\n"
        f"Task:\nEstimate the level of {task_line} on the {dimension} dimension.\n\n"
        f"Definition:\n{DIMENSION_DEFINITIONS[dimension][task]}\n\n"
        f"Instruction:\n"
        f"- Use the full audio-visual content of the clip.\n"
        f"- If a transcript is provided, it may contain errors and is for reference only.\n"
        f"- Rate the {dimension} on a 1-9 scale.\n"
        f"- 1 means extremely low {dimension}.\n"
        f"- 9 means extremely high {dimension}.\n"
        f"- Answer with only one number from 1 to 9.\n\n"
        f"Transcript reference:\n{transcript}"
    )


def compute_dimension_score_from_logits(step_logits, score_token_map: dict[str, list[int]], torch_module) -> dict[str, Any]:
    candidate_logits = []
    for score in range(1, 10):
        token_ids = score_token_map[str(score)]
        token_logits = step_logits[token_ids]
        aggregated_logit = torch_module.logsumexp(token_logits, dim=0)
        candidate_logits.append(aggregated_logit)
    candidate_logits_tensor = torch_module.stack(candidate_logits)
    probs = torch_module.softmax(candidate_logits_tensor, dim=0)
    score_values = torch_module.arange(1, 10, dtype=probs.dtype, device=probs.device)
    weighted_score = torch_module.sum(probs * score_values).item()
    distribution = {str(index + 1): float(probs[index].item()) for index in range(9)}
    top_choice = int(torch_module.argmax(probs).item()) + 1
    return {
        "score": float(weighted_score),
        "distribution": distribution,
        "top_choice": top_choice,
    }


def score_dimension(runtime: dict[str, Any], sample: dict[str, Any], video_dir: Path, task: str, dimension: str) -> dict[str, Any]:
    torch = runtime["torch"]
    model = runtime["model"]
    processor = runtime["processor"]
    score_token_map = runtime["score_token_map"]
    video_path = video_dir / sample["video"]
    conversation = build_single_video_conversation(str(video_path), build_dimension_prompt(sample, task, dimension))
    inputs = prepare_generation_inputs(runtime, conversation, use_audio=True)
    generation_output = model.generate(
        **inputs,
        use_audio_in_video=True,
        return_audio=False,
        max_new_tokens=1,
        output_scores=True,
        return_dict_in_generate=True,
    )
    step_logits = generation_output.scores[0][0]
    result = compute_dimension_score_from_logits(step_logits, score_token_map, torch)
    first_token = generation_output.sequences[0, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(first_token.unsqueeze(0), skip_special_tokens=True, clean_up_tokenization_spaces=False)
    result["raw_answer"] = decoded[0].strip() if decoded else ""
    torch.cuda.empty_cache()
    return result


def score_sample_dimensions(runtime: dict[str, Any], sample: dict[str, Any], video_dir: Path, task: str) -> dict[str, Any]:
    return {
        "valence": score_dimension(runtime, sample, video_dir, task, "valence"),
        "arousal": score_dimension(runtime, sample, video_dir, task, "arousal"),
        "dominance": score_dimension(runtime, sample, video_dir, task, "dominance"),
    }


def load_samples(input_path: Path, sample_id: int | None = None, max_samples: int | None = None, task: str | None = None) -> list[dict[str, Any]]:
    samples = load_records(input_path, task)
    if sample_id is not None:
        samples = [sample for sample in samples if sample.get("sample_id") == sample_id]
    if max_samples is not None:
        samples = samples[:max_samples]
    return samples


def load_existing_results(output_path: Path) -> dict[str, Any]:
    if not output_path.exists():
        return {"results": []}
    with output_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_output(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def has_complete_vad_result(item: dict[str, Any], model_name: str) -> bool:
    model_block = item.get(model_name, {})
    vad_scores = model_block.get("vad_scores", {})
    return all(dimension in vad_scores for dimension in ("valence", "arousal", "dominance"))


def split_results_for_resume(existing_results: list[dict[str, Any]], model_name: str) -> list[dict[str, Any]]:
    return [item for item in existing_results if has_complete_vad_result(item, model_name)]


def build_payload(results: list[dict[str, Any]], task: str, model_name: str, input_json: Path, video_dir: Path) -> dict[str, Any]:
    sorted_results = sorted(results, key=lambda item: item.get("sample_id", item.get("id", 0)))
    return {
        "task": task,
        "model_name": model_name,
        "input_json": str(input_json),
        "input_sha256": input_sha256(input_json),
        "video_dir": str(video_dir),
        "results": sorted_results,
        "summary": compute_metrics(sorted_results, model_name),
    }


def _rankdata(values: list[float]) -> list[float]:
    indexed_values = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed_values):
        next_index = index + 1
        while next_index < len(indexed_values) and indexed_values[next_index][1] == indexed_values[index][1]:
            next_index += 1
        average_rank = (index + next_index - 1) / 2.0 + 1.0
        for position in range(index, next_index):
            ranks[indexed_values[position][0]] = average_rank
        index = next_index
    return ranks


def _pearson(x_values: list[float], y_values: list[float]) -> float | None:
    if len(x_values) != len(y_values) or len(x_values) < 2:
        return None
    mean_x = sum(x_values) / len(x_values)
    mean_y = sum(y_values) / len(y_values)
    centered_x = [x_val - mean_x for x_val in x_values]
    centered_y = [y_val - mean_y for y_val in y_values]
    numerator = sum(x_val * y_val for x_val, y_val in zip(centered_x, centered_y))
    denom_x = math.sqrt(sum(x_val * x_val for x_val in centered_x))
    denom_y = math.sqrt(sum(y_val * y_val for y_val in centered_y))
    if denom_x == 0 or denom_y == 0:
        return None
    return numerator / (denom_x * denom_y)


def compute_metrics(results: list[dict[str, Any]], model_name: str) -> dict[str, Any]:
    metrics: dict[str, dict[str, float | None]] = {}
    metric_count = 0
    for dimension in ("valence", "arousal", "dominance"):
        predicted: list[float] = []
        golden: list[float] = []
        for item in results:
            model_block = item.get(model_name, {})
            vad_scores = model_block.get("vad_scores", {})
            final_vad = item.get("final_VAD", {})
            pred_value = vad_scores.get(dimension)
            gold_value = final_vad.get(dimension)
            if pred_value is None or gold_value is None:
                continue
            predicted.append(float(pred_value))
            golden.append(float(gold_value))
        metric_count = max(metric_count, len(predicted))
        if len(predicted) >= 2:
            plcc = _pearson(predicted, golden)
            srcc = _pearson(_rankdata(predicted), _rankdata(golden))
        else:
            plcc = None
            srcc = None
        metrics[dimension] = {
            "srcc": round(srcc, 6) if srcc is not None else None,
            "plcc": round(plcc, 6) if plcc is not None else None,
        }
    return {"sample_count": len(results), "metric_count": metric_count, "metrics": metrics}


def print_sample_progress(*, processed_samples: int, total_samples: int, sample_id: int | None, scores: dict[str, float], eta_seconds: float) -> None:
    print(
        f"[{processed_samples}/{total_samples}] sample_id={sample_id} "
        f"valence={scores.get('valence')} arousal={scores.get('arousal')} dominance={scores.get('dominance')} "
        f"ETA={format_eta(eta_seconds)}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_name = args.model_name or get_model_spec(args.model_key).display_name
    runtime_paths = resolve_runtime_paths(args)
    input_json = runtime_paths["input_json"]
    video_dir = runtime_paths["video_dir"]
    output_json = runtime_paths["output_json"]

    samples = load_samples(input_json, sample_id=args.sample_id, max_samples=args.max_samples, task=args.task)
    validate_samples(samples, "vad", args.task, video_dir)
    if args.dry_run:
        print(f"Validated {len(samples)} vad samples for {args.task}; no model loaded.")
        return 0

    existing_payload = load_existing_results(output_json) if args.resume else {"results": []}
    selected_ids = {sample["sample_id"] for sample in samples}
    existing_results = [record for record in split_results_for_resume(resume_results(existing_payload, args.task, model_name, input_json), model_name)
                        if record.get("sample_id") in selected_ids]
    existing_keys = {item.get("sample_id", item.get("id")) for item in existing_results}
    results = list(existing_results)
    pending_samples = [sample for sample in samples if not (args.resume and sample.get("sample_id", sample.get("id")) in existing_keys)]
    runtime = create_vad_inference_runtime(args.model_path, args.model_key) if pending_samples else None
    total_pending_samples = len(pending_samples)
    processed = 0
    start_time = time.perf_counter()

    print(
        f"Starting VAD scoring: task={args.task} input_json={input_json} video_dir={video_dir} output_json={output_json} "
        f"model_path={args.model_path} pending_samples={total_pending_samples}",
        flush=True,
    )

    for sample in pending_samples:
        sample_copy = dict(sample)
        sample_identifier = sample.get("sample_id", sample.get("id"))
        try:
            dimension_outputs = score_sample_dimensions(runtime, sample, video_dir, args.task)
            sample_copy[model_name] = {
                "vad_scores": {dimension: payload["score"] for dimension, payload in dimension_outputs.items()},
                "vad_logits": dimension_outputs,
            }
            processed += 1
            eta_seconds = estimate_remaining_seconds(start_time, processed, total_pending_samples, time.perf_counter())
            print_sample_progress(
                processed_samples=processed,
                total_samples=total_pending_samples,
                sample_id=sample_identifier,
                scores=sample_copy[model_name]["vad_scores"],
                eta_seconds=eta_seconds,
            )
        except Exception as exc:
            print(f"[ERROR] sample_id={sample_identifier} error={type(exc).__name__}: {exc}", flush=True)
            sample_copy[model_name] = {
                "vad_scores": {},
                "vad_logits": {},
                f"error({model_name})": str(exc),
            }
        results.append(sample_copy)
        if processed % CHECKPOINT_EVERY_SAMPLES == 0:
            save_output(output_json, build_payload(results, args.task, model_name, input_json, video_dir))

    final_payload = build_payload(results, args.task, model_name, input_json, video_dir)
    save_output(output_json, final_payload)
    summary = final_payload["summary"]
    print(f"Saved samples: {summary['sample_count']}", flush=True)
    for dimension, metric_values in summary["metrics"].items():
        print(f"{dimension}: SRCC={metric_values['srcc']} PLCC={metric_values['plcc']}", flush=True)
    return int(any(f"error({model_name})" in record.get(model_name, {}) for record in results))


if __name__ == "__main__":
    raise SystemExit(main())
