from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from data_contract import input_sha256, infer_video_dir, load_records, validate_samples, resume_results, qa_result_complete, normalize_answer, repair_null_correct_options

from utils import (
    DEFAULT_MODEL_KEY,
    build_default_paths,
    build_single_video_conversation,
    create_inference_runtime,
    generate_text_response,
    get_model_spec,
)


CHECKPOINT_EVERY_QUESTIONS = 10
MODEL_KEY = DEFAULT_MODEL_KEY
MODEL_PATH = get_model_spec(MODEL_KEY).default_model_path
TASK_DEFAULT_PATHS = {
    "evoked": build_default_paths(
        "evoked_QA_results_all_corrected.json",
        "single_video_qa_evoked_output.json",
        video_subdir="videos/evoked",
    ),
    "expressed": build_default_paths(
        "expressed_QA_results_all_corrected.json",
        "single_video_qa_expressed_output.json",
        video_subdir="videos/expressed",
    ),
}


TASK_PROMPTS = {
    ("evoked", "qa_judge"): (
        "You are answering a multiple-choice question about the emotion EVOKED in the viewer by an audio-video clip.\n\n"
        "Task definition:\n"
        "- Focus on the emotion that the video is likely to evoke in a viewer.\n"
        "- Consider both visual and auditory cues together.\n"
        "- If a transcript is provided, it may contain errors and is for reference only.\n\n"
        "Instruction:\n"
        "- Answer only based on the given video (and optional transcript reference).\n"
        "- Choose the single best option for the question below.\n"
        "- Output ONLY one option letter and nothing else."
    ),
    ("evoked", "qa_choose"): (
        "You are answering a multiple-choice question about the emotion EVOKED in the viewer by an audio-video clip.\n\n"
        "Task definition:\n"
        "- Judge the emotional impact on the viewer, not the emotion expressed by the person in the video.\n"
        "- Use the full audio-visual content to infer what a viewer would likely feel.\n"
        "- If a transcript is provided, it may contain errors and is for reference only.\n\n"
        "Instruction:\n"
        "- Select the single best option.\n"
        "- Output ONLY the option letter (for example: A, B, or C).\n"
        "- Do not output any explanation or extra text."
    ),
    ("expressed", "qa_judge"): (
        "You are answering a multiple-choice question about the emotion EXPRESSED by the person or main subject in an audio-video clip.\n\n"
        "Task definition:\n"
        "- Focus on the emotion expressed by the person, face, voice, body movement, and behavior in the video.\n"
        "- Do NOT answer based on what the viewer may feel.\n"
        "- Consider both audio and visual cues together.\n"
        "- If a transcript is provided, it may contain errors and is for reference only.\n\n"
        "Instruction:\n"
        "- Choose the single best option for the question below.\n"
        "- Output ONLY one option letter and nothing else."
    ),
    ("expressed", "qa_choose"): (
        "You are answering a multiple-choice question about the emotion EXPRESSED by the person or main subject in an audio-video clip.\n\n"
        "Task definition:\n"
        "- Infer the emotion being expressed in the clip, rather than the emotion evoked in the viewer.\n"
        "- Use facial expression, body language, vocal tone, speaking style, and scene behavior.\n"
        "- If a transcript is provided, it may contain errors and is for reference only.\n\n"
        "Instruction:\n"
        "- Select the single best option.\n"
        "- Output ONLY the option letter (for example: A, B, or C).\n"
        "- Do not output any explanation or extra text."
    ),
}

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-video QA inference.")
    parser.add_argument("--dry-run", action="store_true", help="Validate selected records and video paths without loading the model or writing predictions.")
    parser.add_argument("--task", choices=("evoked", "expressed"), required=True)
    parser.add_argument("--input-json", default=None)
    parser.add_argument("--reference-json", default=None, help="Matching fixed GT JSON used only to recover null correct-emotion options; auto-detected in sibling fixed/ by default.")
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--model-key", default=MODEL_KEY)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sample-id", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-audio-in-video", action=argparse.BooleanOptionalAction, default=True)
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


def estimate_remaining_seconds(start_time: float, completed_questions: int, total_questions: int, current_time: float) -> float:
    if completed_questions <= 0:
        return 0.0
    elapsed = max(0.0, current_time - start_time)
    average_per_question = elapsed / completed_questions
    remaining_questions = max(0, total_questions - completed_questions)
    return average_per_question * remaining_questions


def print_question_progress(
    *,
    processed_questions: int,
    total_questions: int,
    sample_id: int,
    qa_key: str,
    pred_answer: str | None,
    gold_answer: str,
    is_valid: bool,
    is_correct: bool,
    raw_output: str,
    eta_seconds: float,
) -> None:
    compact_raw_output = raw_output.replace("\n", " ").strip()
    print(
        f"[{processed_questions}/{total_questions}] "
        f"sample_id={sample_id} {qa_key} "
        f"pred={pred_answer or 'INVALID'} gold={gold_answer} "
        f"valid={is_valid} correct={is_correct} "
        f"ETA={format_eta(eta_seconds)} raw={compact_raw_output}"
    )


def format_options(options: dict[str, str]) -> str:
    return "\n".join(f"{letter}: {text}" for letter, text in options.items())


def build_prompt(sample: dict[str, Any], qa_key: str, task: str) -> str:
    qa_item = sample[qa_key]
    transcript = (sample.get("transcript") or "").strip()
    transcript_block = ""
    if transcript:
        transcript_block = (
            "\n\nReference transcript (may contain errors and is for reference only):\n"
            f"{transcript}"
        )

    return (
        f"{TASK_PROMPTS[(task, qa_key)]}\n\n"
        f"Question:\n{qa_item['question']}\n\n"
        f"Options:\n{format_options(qa_item['options'])}"
        f"{transcript_block}"
    )


def extract_option_letter(raw_text: str, valid_options: set[str]) -> str | None:
    if not raw_text:
        return None
    cleaned = raw_text.strip().upper()
    if cleaned in valid_options:
        return cleaned

    pattern = r"\b(" + "|".join(sorted(re.escape(option) for option in valid_options)) + r")\b"
    match = re.search(pattern, cleaned)
    if match:
        return match.group(1)
    return None


def normalize_gold_answer(answer: Any, options: dict[str, str]) -> str:
    return normalize_answer(answer, options)


def build_question_result(qa_item: dict[str, Any], raw_output: str, pred_answer: str | None, model_name: str) -> dict[str, Any]:
    gold_answer = normalize_gold_answer(qa_item["answer"], qa_item["options"])
    pred_key = f"pred_answer({model_name})"
    raw_key = f"raw_output({model_name})"
    valid_key = f"is_valid({model_name})"
    correct_key = f"is_correct({model_name})"
    is_valid = pred_answer is not None
    return {
        **{key: qa_item[key] for key in ("index", "perception") if key in qa_item},
        "question": qa_item["question"],
        "options": qa_item["options"],
        "gold_answer": gold_answer,
        pred_key: pred_answer,
        raw_key: raw_output,
        valid_key: is_valid,
        correct_key: is_valid and pred_answer == gold_answer,
    }


def build_result_record(sample: dict[str, Any], per_question: dict[str, dict[str, Any]], task: str) -> dict[str, Any]:
    return {
        "sample_id": sample["sample_id"],
        "sample_video_name": sample["sample_video_name"],
        "task": task,
        "transcript_used": bool((sample.get("transcript") or "").strip()),
        "qa_judge": per_question["qa_judge"],
        "qa_choose": per_question["qa_choose"],
        **({"input_repairs": sample["input_repairs"]} if "input_repairs" in sample else {}),
    }


def compute_summary(results: list[dict[str, Any]], model_name: str) -> dict[str, Any]:
    valid_key = f"is_valid({model_name})"
    correct_key = f"is_correct({model_name})"
    total_questions = len(results) * 2
    valid_count = 0
    correct_count = 0
    judge_correct = 0
    choose_correct = 0

    for record in results:
        for qa_key in ("qa_judge", "qa_choose"):
            qa_result = record[qa_key]
            if qa_result.get(valid_key):
                valid_count += 1
            if qa_result.get(correct_key):
                correct_count += 1
                if qa_key == "qa_judge":
                    judge_correct += 1
                else:
                    choose_correct += 1

    return {
        "sample_count": len(results),
        "total_question_count": total_questions,
        "valid_response_count": valid_count,
        "valid_response_rate": round(valid_count / total_questions, 6) if total_questions else 0.0,
        "overall_accuracy": round(correct_count / total_questions, 6) if total_questions else 0.0,
        "judge_accuracy": round(judge_correct / len(results), 6) if results else 0.0,
        "choose_accuracy": round(choose_correct / len(results), 6) if results else 0.0,
    }


def load_samples(input_path: Path, task: str, sample_id: int | None = None, max_samples: int | None = None, reference_json: Path | None = None) -> list[dict[str, Any]]:
    filtered = load_records(input_path, task)
    if sample_id is not None:
        filtered = [sample for sample in filtered if sample.get("sample_id") == sample_id]
    if max_samples is not None:
        filtered = filtered[:max_samples]
    repair_null_correct_options(filtered, input_path, task, reference_json)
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
    raw_text = generate_text_response(
        runtime,
        build_single_video_conversation(str(video_path), prompt),
        use_audio=use_audio_in_video,
        max_new_tokens=1024,
    )
    return raw_text.strip()


def run_sample(
    runtime: dict[str, Any],
    sample: dict[str, Any],
    task: str,
    model_name: str,
    video_dir: Path,
    use_audio_in_video: bool = True,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    video_path = video_dir / sample["sample_video_name"]
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    per_question: dict[str, dict[str, Any]] = {}
    for qa_key in ("qa_judge", "qa_choose"):
        qa_item = sample[qa_key]
        prompt = build_prompt(sample=sample, qa_key=qa_key, task=task)
        raw_output = generate_model_answer(
            runtime=runtime,
            video_path=video_path,
            prompt=prompt,
            use_audio_in_video=use_audio_in_video,
        )
        pred_answer = extract_option_letter(raw_output, set(qa_item["options"].keys()))
        question_result = build_question_result(qa_item, raw_output, pred_answer, model_name)
        per_question[qa_key] = question_result
        if progress_callback is not None:
            progress_callback(sample=sample, qa_key=qa_key, question_result=question_result)

    return build_result_record(sample=sample, per_question=per_question, task=task)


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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_name = args.model_name or get_model_spec(args.model_key).display_name
    runtime_paths = resolve_runtime_paths(args)
    input_json = runtime_paths["input_json"]
    video_dir = runtime_paths["video_dir"]
    output_json = runtime_paths["output_json"]
    samples = load_samples(input_json, args.task, sample_id=args.sample_id, max_samples=args.max_samples, reference_json=Path(args.reference_json) if args.reference_json else None)
    validate_samples(samples, "single_qa", args.task, video_dir)
    if args.dry_run:
        print(f"Validated {len(samples)} single_qa samples for {args.task}; no model loaded.")
        return 0


    existing_payload = load_existing_results(output_json) if args.resume else {"results": []}
    selected_keys = {sample["sample_id"] for sample in samples}
    existing_results = [record for record in resume_results(existing_payload, args.task, model_name, input_json)
                        if record.get("sample_id") in selected_keys and qa_result_complete(record, model_name)]
    completed_ids = {record["sample_id"] for record in existing_results}
    results = list(existing_results)
    pending_samples = [sample for sample in samples if not (args.resume and sample["sample_id"] in completed_ids)]
    total_pending_questions = len(pending_samples) * 2
    processed_questions = 0
    last_checkpoint_questions = 0
    start_time = time.perf_counter()
    runtime = create_inference_runtime(args.model_path, model_key=args.model_key) if pending_samples else None

    def progress_callback(*, sample: dict[str, Any], qa_key: str, question_result: dict[str, Any]) -> None:
        nonlocal processed_questions
        processed_questions += 1
        current_time = time.perf_counter()
        eta_seconds = estimate_remaining_seconds(
            start_time=start_time,
            completed_questions=processed_questions,
            total_questions=total_pending_questions,
            current_time=current_time,
        )
        print_question_progress(
            processed_questions=processed_questions,
            total_questions=total_pending_questions,
            sample_id=sample["sample_id"],
            qa_key=qa_key,
            pred_answer=question_result.get(f"pred_answer({model_name})"),
            gold_answer=question_result["gold_answer"],
            is_valid=question_result.get(f"is_valid({model_name})", False),
            is_correct=question_result.get(f"is_correct({model_name})", False),
            raw_output=question_result.get(f"raw_output({model_name})", ""),
            eta_seconds=eta_seconds,
        )

    for sample in pending_samples:
        try:
            result_record = run_sample(
                runtime=runtime,
                sample=sample,
                task=args.task,
                model_name=model_name,
                video_dir=video_dir,
                use_audio_in_video=args.use_audio_in_video,
                progress_callback=progress_callback,
            )
        except Exception as exc:
            error_key = f"error({model_name})"
            result_record = {
                "sample_id": sample["sample_id"],
                "sample_video_name": sample["sample_video_name"],
                "task": args.task,
                "transcript_used": bool((sample.get("transcript") or "").strip()),
                "qa_judge": {**{key: sample["qa_judge"][key] for key in ("index", "perception") if key in sample["qa_judge"]}, error_key: str(exc)},
                "qa_choose": {**{key: sample["qa_choose"][key] for key in ("index", "perception") if key in sample["qa_choose"]}, error_key: str(exc)},
            }

        results.append(result_record)
        if processed_questions - last_checkpoint_questions >= CHECKPOINT_EVERY_QUESTIONS:
            payload = build_payload(results=results, task=args.task, model_name=model_name, input_json=input_json, video_dir=video_dir)
            save_output(output_json, payload)
            last_checkpoint_questions = processed_questions

    final_payload = build_payload(results=results, task=args.task, model_name=model_name, input_json=input_json, video_dir=video_dir)
    save_output(output_json, final_payload)
    summary = final_payload["summary"]
    print(f"Valid responses: {summary['valid_response_count']}/{summary['total_question_count']}")
    print(f"Overall accuracy: {summary['overall_accuracy']:.6f}")
    print(f"Judge accuracy: {summary['judge_accuracy']:.6f}")
    print(f"Choose accuracy: {summary['choose_accuracy']:.6f}")
    return int(any(f"error({model_name})" in record.get(key, {}) for record in results for key in ("qa_judge", "qa_choose")))


if __name__ == "__main__":
    raise SystemExit(main())
