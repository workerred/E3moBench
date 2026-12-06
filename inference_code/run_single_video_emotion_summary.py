from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from data_contract import input_sha256, infer_video_dir, load_records, validate_samples, resume_results, qa_result_complete

from utils import (
    DEFAULT_MODEL_KEY,
    build_default_paths,
    build_single_video_conversation,
    create_inference_runtime,
    get_model_spec,
)


CHECKPOINT_EVERY_SAMPLES = 10
MODEL_KEY = DEFAULT_MODEL_KEY
MODEL_PATH = get_model_spec(MODEL_KEY).default_model_path

TASK_DEFAULT_PATHS = {
    "evoked": build_default_paths(
        "evoked_merged_gt_fixed.json",
        "single_video_emotion_summary_evoked_output.json",
        video_subdir="videos/evoked",
    ),
    "expressed": build_default_paths(
        "expressed_merged_gt_fixed.json",
        "single_video_emotion_summary_expressed_output.json",
        video_subdir="videos/expressed",
    ),
}

PROMPTS = {
    "evoked": (
        "You are analyzing a single audio-video clip.\n\n"
        "Task definition:\n"
        "- Focus on the emotion EVOKED in the viewer by this clip.\n"
        "- Use both the visual and auditory information in the video.\n"
        "- If a transcript is provided, it may contain errors and is for reference only.\n\n"
        "Instruction:\n"
        "- First give a detailed explanation of how the clip is likely to affect the viewer emotionally.\n"
        "- Then explicitly provide the single dominant emotion.\n"
        "- Then explicitly provide all relevant emotions supported by the clip.\n"
        "- The dominant emotion must also appear in the all-emotions list.\n"
        "- Use concise English emotion words or short phrases.\n"
        "- Output strictly in the following format and do not add extra sections."
    ),
    "expressed": (
        "You are analyzing a single audio-video clip.\n\n"
        "Task definition:\n"
        "- Focus on the emotion EXPRESSED by the person or main subject in this clip.\n"
        "- Use both the visual and auditory information in the video.\n"
        "- Consider facial expression, body movement, vocal tone, speaking style, and visible behavior.\n"
        "- If a transcript is provided, it may contain errors and is for reference only.\n\n"
        "Instruction:\n"
        "- First give a detailed explanation of the expressed emotion in the clip.\n"
        "- Then explicitly provide the single dominant emotion.\n"
        "- Then explicitly provide all relevant emotions supported by the clip.\n"
        "- The dominant emotion must also appear in the all-emotions list.\n"
        "- Use concise English emotion words or short phrases.\n"
        "- Output strictly in the following format and do not add extra sections."
    ),
}


def remux_video_strip_metadata(video_path: str) -> str:
    temp_dir = Path(tempfile.gettempdir()) / "appendix_video_remux"
    temp_dir.mkdir(parents=True, exist_ok=True)
    fixed_path = temp_dir / f"{uuid.uuid4().hex}.mp4"
    command = [
        "ffmpeg",
        "-i",
        video_path,
        "-map",
        "0",
        "-map_metadata",
        "-1",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        str(fixed_path),
        "-y",
    ]
    completed = subprocess.run(command, capture_output=True, text=False, check=False)
    stderr_text = completed.stderr.decode("utf-8", errors="replace") if isinstance(completed.stderr, (bytes, bytearray)) else str(completed.stderr)
    if completed.returncode != 0 or not fixed_path.exists():
        raise RuntimeError(f"ffmpeg remux failed for {video_path}\nstderr:\n{stderr_text}")
    return str(fixed_path)


def run_single_video_model(runtime: dict[str, Any], video_path: str, prompt: str, use_audio: bool = True) -> str:
    torch = runtime["torch"]
    process_mm_info = runtime["process_mm_info"]
    model = runtime["model"]
    processor = runtime["processor"]
    conversation = build_single_video_conversation(video_path, prompt)
    temp_fixed_video = None
    try:
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        try:
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
        except UnicodeDecodeError:
            temp_fixed_video = remux_video_strip_metadata(video_path)
            conversation = build_single_video_conversation(temp_fixed_video, prompt)
            text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio,
        )
        inputs = inputs.to(model.device).to(model.dtype)
        text_ids = model.generate(**inputs, use_audio_in_video=use_audio, return_audio=False, max_new_tokens=1024)
        generated_ids = text_ids[:, inputs["input_ids"].shape[1]:]
        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        torch.cuda.empty_cache()
        return decoded[0] if decoded else ""
    finally:
        if temp_fixed_video and os.path.exists(temp_fixed_video):
            os.remove(temp_fixed_video)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-video emotion summary inference.")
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
    minutes, remaining_seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"
    return f"{minutes:02d}:{remaining_seconds:02d}"


def estimate_remaining_seconds(start_time: float, completed_items: int, total_items: int, current_time: float) -> float:
    if completed_items <= 0:
        return 0.0
    elapsed = max(0.0, current_time - start_time)
    return (elapsed / completed_items) * max(0, total_items - completed_items)


def build_prompt(sample: dict[str, Any], task: str) -> str:
    transcript = (sample.get("transcript") or "").strip() or "[Empty transcript / no reliable transcript available]"
    return (
        f"{PROMPTS[task]}\n\n"
        f"Video transcript reference:\n{transcript}\n\n"
        "Output format:\n"
        "[Detailed Reasoning]: (3-6 sentences)\n"
        "[Dominant Emotion]: (one emotion only)\n"
        "[All Emotions]: (emotion1, emotion2, emotion3, ...)"
    )


def parse_model_output(raw_text: str) -> dict[str, Any]:
    def extract_block(tag: str) -> str:
        pattern = rf"\[{re.escape(tag)}\]\s*:?\s*(.*?)(?=\n\[[^\]]+\]\s*:?|\Z)"
        match = re.search(pattern, raw_text, re.DOTALL)
        return match.group(1).strip() if match else ""

    reasoning = extract_block("Detailed Reasoning")
    dominant = extract_block("Dominant Emotion")
    all_emotions_raw = extract_block("All Emotions")
    all_emotions = [item.strip() for item in all_emotions_raw.split(',') if item.strip()]
    return {
        "detailed_reasoning": reasoning,
        "dominant_emotion": dominant,
        "all_emotions": all_emotions,
    }


def build_result_record(sample: dict[str, Any], raw_output: str, parsed_output: dict[str, Any], task: str, model_name: str) -> dict[str, Any]:
    return {
        "sample_id": sample["sample_id"],
        "sample_video_name": sample["sample_video_name"],
        "task": task,
        **{key: sample[key] for key in ("gt_domain", "gt_dominant_emotion", "gt_ov_emotions", "final_VAD") if key in sample},
        "transcript_used": bool((sample.get("transcript") or "").strip()),
        f"raw_output({model_name})": raw_output,
        f"detailed_reasoning({model_name})": parsed_output["detailed_reasoning"],
        f"dominant_emotion({model_name})": parsed_output["dominant_emotion"],
        f"all_emotions({model_name})": parsed_output["all_emotions"],
        f"is_valid({model_name})": bool(parsed_output["detailed_reasoning"] and parsed_output["dominant_emotion"] and parsed_output["all_emotions"]),
    }


def compute_summary(results: list[dict[str, Any]], model_name: str) -> dict[str, Any]:
    valid_key = f"is_valid({model_name})"
    valid_count = sum(1 for item in results if item.get(valid_key))
    sample_count = len(results)
    return {
        "sample_count": sample_count,
        "valid_response_count": valid_count,
        "valid_response_rate": round(valid_count / sample_count, 6) if sample_count else 0.0,
    }


def build_payload(results: list[dict[str, Any]], task: str, model_name: str, input_json: Path, video_dir: Path) -> dict[str, Any]:
    sorted_results = sorted(results, key=lambda item: item["sample_id"])
    return {
        "task": task,
        "model_name": model_name,
        "input_json": str(input_json),
        "input_sha256": input_sha256(input_json),
        "video_dir": str(video_dir),
        "results": sorted_results,
        "summary": compute_summary(sorted_results, model_name),
    }


def print_sample_progress(*, processed_samples: int, total_samples: int, sample_id: int, dominant_emotion: str, eta_seconds: float) -> None:
    print(f"[{processed_samples}/{total_samples}] sample_id={sample_id} dominant={dominant_emotion or 'UNKNOWN'} ETA={format_eta(eta_seconds)}")


def load_samples(input_path: Path, task: str, sample_id: int | None = None, max_samples: int | None = None) -> list[dict[str, Any]]:
    filtered = load_records(input_path, task)
    if sample_id is not None:
        filtered = [sample for sample in filtered if sample.get("sample_id") == sample_id]
    if max_samples is not None:
        filtered = filtered[:max_samples]
    return filtered


def load_existing_results(output_path: Path) -> dict[str, Any]:
    if not output_path.exists():
        return {"results": []}
    with output_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_output(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def generate_model_answer(runtime: dict[str, Any], video_path: Path, prompt: str, use_audio_in_video: bool = True) -> str:
    return run_single_video_model(runtime, str(video_path), prompt, use_audio=use_audio_in_video).strip()


def generate_model_answer_for_sample(runtime: dict[str, Any], sample: dict[str, Any], video_dir: Path, args: argparse.Namespace) -> str:
    video_path = video_dir / sample["sample_video_name"]
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    return generate_model_answer(runtime, video_path, build_prompt(sample, args.task), use_audio_in_video=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_name = args.model_name or get_model_spec(args.model_key).display_name
    runtime_paths = resolve_runtime_paths(args)
    input_json = runtime_paths["input_json"]
    video_dir = runtime_paths["video_dir"]
    output_json = runtime_paths["output_json"]
    samples = load_samples(input_json, args.task, sample_id=args.sample_id, max_samples=args.max_samples)
    validate_samples(samples, "emotion", args.task, video_dir)
    if args.dry_run:
        print(f"Validated {len(samples)} emotion samples for {args.task}; no model loaded.")
        return 0


    existing_payload = load_existing_results(output_json) if args.resume else {"results": []}
    selected_ids = {sample["sample_id"] for sample in samples}
    existing_results = [record for record in resume_results(existing_payload, args.task, model_name, input_json)
                        if record.get("sample_id") in selected_ids and f"raw_output({model_name})" in record and f"error({model_name})" not in record]
    completed_ids = {record["sample_id"] for record in existing_results}
    results = list(existing_results)
    pending_samples = [sample for sample in samples if not (args.resume and sample["sample_id"] in completed_ids)]
    total_pending_samples = len(pending_samples)
    processed_samples = 0
    last_checkpoint_samples = 0
    start_time = time.perf_counter()
    runtime = create_inference_runtime(args.model_path, model_key=args.model_key) if pending_samples else None

    for sample in pending_samples:
        try:
            raw_output = generate_model_answer_for_sample(runtime, sample, video_dir, args)
            parsed_output = parse_model_output(raw_output)
            result_record = build_result_record(sample, raw_output, parsed_output, args.task, model_name)
        except Exception as exc:
            parsed_output = {"dominant_emotion": ""}
            result_record = {
                "sample_id": sample["sample_id"], "sample_video_name": sample["sample_video_name"], "task": args.task,
                **{key: sample[key] for key in ("gt_domain", "gt_dominant_emotion", "gt_ov_emotions", "final_VAD") if key in sample},
                f"error({model_name})": str(exc), f"is_valid({model_name})": False,
            }
            print(f"[ERROR] sample_id={sample['sample_id']} {type(exc).__name__}: {exc}")
        results.append(result_record)
        processed_samples += 1
        eta_seconds = estimate_remaining_seconds(start_time, processed_samples, total_pending_samples, time.perf_counter())
        print_sample_progress(processed_samples=processed_samples, total_samples=total_pending_samples, sample_id=sample["sample_id"], dominant_emotion=parsed_output["dominant_emotion"], eta_seconds=eta_seconds)
        if processed_samples - last_checkpoint_samples >= CHECKPOINT_EVERY_SAMPLES:
            payload = build_payload(results, args.task, model_name, input_json, video_dir)
            save_output(output_json, payload)
            last_checkpoint_samples = processed_samples

    final_payload = build_payload(results, args.task, model_name, input_json, video_dir)
    save_output(output_json, final_payload)
    summary = final_payload["summary"]
    print(f"Valid responses: {summary['valid_response_count']}/{summary['sample_count']}")
    return int(any(f"error({model_name})" in record for record in results))


if __name__ == "__main__":
    raise SystemExit(main())
