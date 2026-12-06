"""Model-free checks for the released fixed and QA JSON files."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def load_records(path: Path, task: str | None = None) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("Input must be a JSON array of sample objects, not a report or output payload.")
    for item in records:
        reject_legacy_anchor(item)
    if task is not None:
        records = [item for item in records if item.get("_qa_type", item.get("gt_domain")) == task]
    if not records:
        raise ValueError(f"No samples found for task={task!r}; check the input file and domain keys.")
    return records


def normalize_options(options: list[str] | dict[str, str]) -> dict[str, str]:
    if isinstance(options, list):
        return {chr(ord("A") + i): text for i, text in enumerate(options)}
    if isinstance(options, dict):
        return options
    raise ValueError("QA options must be a letter-to-text object or an ordered text list.")


def normalize_answer(answer: Any, options: dict[str, str]) -> str:
    if isinstance(answer, bool):
        target = str(answer).lower()
    else:
        target = str(answer).strip()
        if target.upper() in options:
            return target.upper()
    matches = [letter for letter, text in options.items() if isinstance(text, str) and text.strip().casefold() == target.casefold()]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Cannot uniquely map answer {answer!r} to the options")


def repair_null_correct_options(samples: list[dict[str, Any]], input_path: Path, task: str, reference_json: Path | None = None) -> None:
    """Recover missing dominant-emotion options from final GT, without editing source JSON."""
    affected = [sample for sample in samples if any(value is None for value in sample["qa_choose"]["options"].values())]
    if not affected:
        return
    reference_json = reference_json or input_path.parent.parent / "fixed" / f"{task}_merged_gt_fixed_deduplicated.json"
    if not reference_json.is_file():
        raise ValueError("A correct option is null. Supply --reference-json with the matching fixed GT file.")
    references = load_records(reference_json, task)
    by_id = {item["sample_id"]: item for item in references}
    if len(by_id) != len(references):
        raise ValueError("Duplicate sample_id in reference GT")
    for sample in affected:
        qa = sample["qa_choose"]
        answer = str(qa["answer"]).strip().upper()
        missing = [key for key, value in qa["options"].items() if value is None]
        reference = by_id.get(sample["sample_id"], {})
        label = reference.get("gt_dominant_emotion")
        if missing != [answer] or not isinstance(label, str) or not label.strip() or reference.get("sample_video_name") != sample["sample_video_name"]:
            raise ValueError(f"Cannot recover null option for sample_id={sample['sample_id']} from matching final GT")
        if qa.get("perception", "emotion") != "emotion":
            raise ValueError("Null option recovery only supports dominant-emotion questions")
        qa["options"][answer] = label
        sample["input_repairs"] = [{"field": f"qa_choose.options.{answer}", "value": label, "source": "fixed.gt_dominant_emotion"}]
        print(f"[INPUT REPAIR] sample_id={sample['sample_id']} qa_choose.options.{answer}={label!r} from final GT")


def validate_samples(samples: list[dict[str, Any]], mode: str, task: str, video_dir: Path | None = None) -> None:
    """Check every selected record before allocating GPU memory; optionally check files."""
    if not samples:
        raise ValueError("No samples selected; check --sample-id/--pair-key/--max-samples.")
    seen = set()
    for index, sample in enumerate(samples):
        try:
            domain = sample.get("_qa_type", sample.get("gt_domain"))
            if domain is not None and domain != task:
                raise ValueError(f"Domain {domain!r} does not match --task {task!r}")
            if mode == "pair_qa":
                identifier = tuple(sample[side]["sample_id"] for side in ("video_a", "video_b")) + tuple(sample[key]["index"] for key in ("qa_judge", "qa_choose"))
                videos = [sample[side]["video"] for side in ("video_a", "video_b")]
                transcripts = [sample[side].get("transcript") for side in ("video_a", "video_b")]
            else:
                identifier = sample["sample_id"]
                videos = [sample["video"] if mode == "vad" else sample["sample_video_name"]]
                transcripts = [sample.get("transcript")]
            if identifier is None or identifier in seen:
                raise ValueError(f"Missing or duplicate identifier {identifier!r}")
            seen.add(identifier)
            if any(text is not None and not isinstance(text, str) for text in transcripts):
                raise ValueError("transcript must be a string or null")
            for name in videos:
                if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("Video names must be nonempty relative paths under --video-dir")
                if video_dir is not None and not (video_dir / name).is_file():
                    raise FileNotFoundError(f"Video not found: {video_dir / name}")
            if mode in ("single_qa", "pair_qa"):
                for key in ("qa_judge", "qa_choose"):
                    qa = sample[key]
                    if not isinstance(qa["question"], str) or not qa["question"].strip():
                        raise ValueError(f"{key}.question must be nonempty text")
                    options = normalize_options(qa["options"])
                    if not options or any(not isinstance(k, str) or len(k) != 1 or not k.isupper() or not isinstance(v, str) for k, v in options.items()):
                        raise ValueError(f"{key}.options must map uppercase letters to text")
                    normalize_answer(qa["answer"], options)
            elif mode == "vad":
                for dimension in ("valence", "arousal", "dominance"):
                    value = sample["final_VAD"][dimension]
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError(f"final_VAD.{dimension} must be a finite number")
            elif mode == "emotion":
                if not isinstance(sample["gt_dominant_emotion"], str) or not isinstance(sample["gt_ov_emotions"], list):
                    raise ValueError("Expected gt_dominant_emotion text and gt_ov_emotions list")
            else:
                raise ValueError(f"Unknown mode: {mode}")
        except (KeyError, TypeError, ValueError, FileNotFoundError) as exc:
            raise ValueError(f"Invalid {mode} sample at selected index {index}: {exc}") from exc


def resume_results(payload: dict[str, Any], task: str, model_name: str, input_path: Path) -> list[dict[str, Any]]:
    """Reject incompatible runs instead of silently combining predictions."""
    if payload.get("results") and payload.get("input_sha256") != input_sha256(input_path):
        raise ValueError("Resume input_sha256 missing or differs; choose a new --output-json or use --no-resume.")
    for key, expected in (("task", task), ("model_name", model_name), ("input_json", str(input_path))):
        if key in payload and payload[key] != expected:
            raise ValueError(f"Resume {key} differs; choose a new --output-json or use --no-resume.")
    return payload.get("results", [])


def qa_result_complete(record: dict[str, Any], model_name: str) -> bool:
    # Invalid model answers are completed predictions; execution errors are retried.
    return all(f"raw_output({model_name})" in record.get(key, {}) and f"error({model_name})" not in record.get(key, {}) for key in ("qa_judge", "qa_choose"))


def input_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def infer_video_dir(input_path: Path, task: str) -> Path:
    root = input_path.parent
    if root.name in ("fixed", "qa_repair_outputs"):
        root = root.parent
    return root / f"{task}_merged"


def reject_legacy_anchor(record: dict) -> None:
    for manual, standard in (("golden_emotions_compact", "gt_ov_emotions"),
                             ("dominant_DEC_final", "gt_dominant_emotion"), ("golden_vad", "final_VAD")):
        if record.get(manual) is not None and standard in record and record[manual] != record[standard]:
            raise ValueError("Conflicting legacy anchor GT; use huggingface_dataset_release annotations and rerun inference. Historical recognition scores are not comparable.")
