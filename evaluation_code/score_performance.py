"""Recompute saved QA accuracy or VAD SRCC/PLCC using the inference metrics."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from score_ov import validate_input_signature, reject_legacy_anchor, sample_id, domain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference_code"))
import run_single_video_qa as single
import run_pair_video_qa as pair
import run_single_video_vad_scoring as vad
from data_contract import normalize_answer, normalize_options


def record_key(record: dict, mode: str, default_domain: str | None, annotation: bool = False) -> tuple:
    record_domain = domain(record, default_domain)
    if mode != "pair_qa":
        return record_domain, sample_id(record)
    if annotation:
        identifier = pair.build_pair_key(record)
    else:
        identifier = record.get("pair_key")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("Missing stable pair_key")
        components = identifier.split("_")
        if len(components) != 4:
            raise ValueError("Invalid stable pair_key")
        for offset, side in enumerate(("video_a", "video_b")):
            value = record.get(f"{side}_sample_id")
            if value is None or str(value) != components[offset]:
                raise ValueError("pair_key conflicts with video sample IDs")
        for offset, key in enumerate(("qa_judge", "qa_choose"), start=2):
            index = record.get(key, {}).get("index")
            if index is not None and str(index) != components[offset]:
                raise ValueError("pair_key conflicts with question index")
    return record_domain, identifier


def validate_videos(row: dict, reference: dict, mode: str) -> None:
    if mode == "pair_qa":
        pairs = [(row.get(f"{side}_name"), reference[side].get("video")) for side in ("video_a", "video_b")]
    else:
        pairs = [(row.get("sample_video_name", row.get("video")), reference.get("sample_video_name", reference.get("video")))]
    if any(not actual or not expected or actual != expected for actual, expected in pairs):
        raise ValueError("Prediction video differs from input annotations")


def score_saved(payload: dict, mode: str, model_name: str | None = None, gt_records: list[dict] | None = None, gt_sha256: str | None = None) -> dict:
    if gt_records is not None and payload.get("input_sha256") and gt_sha256 != payload["input_sha256"]:
        raise ValueError("External GT input_sha256 missing or differs; supply the SHA256 of the original annotation JSON.")
    model_name = model_name or payload.get("model_name")
    if not model_name:
        raise ValueError("Supply --model-name or a payload model_name")
    updated = deepcopy(payload)
    rows = updated.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty results")
    default_domain = domain(payload)
    default_domain = None if default_domain == "unspecified" else default_domain
    references = {}
    if gt_records is not None:
        if not isinstance(gt_records, list):
            raise ValueError("GT must be an annotation array")
        for record in gt_records:
            reject_legacy_anchor(record)
            key = record_key(record, mode, default_domain, annotation=True)
            if key in references:
                raise ValueError(f"Duplicate annotation key {key}")
            references[key] = record
    seen = set()
    for row in rows:
        reject_legacy_anchor(row)
        key = record_key(row, mode, default_domain)
        if key in seen:
            raise ValueError(f"Duplicate result key {key}")
        seen.add(key)
        reference = references.get(key)
        if gt_records is not None:
            if reference is None:
                raise ValueError(f"Missing annotation for result {key}")
            validate_videos(row, reference, mode)
        if mode == "vad":
            if reference is not None and reference.get("final_VAD") != row.get("final_VAD"):
                raise ValueError("Embedded VAD GT conflicts with input annotations")
            continue
        for question_key in ("qa_judge", "qa_choose"):
            if question_key not in row:
                raise ValueError("Missing QA question result")
            qa = row[question_key]
            pred_key, error_key = f"pred_answer({model_name})", f"error({model_name})"
            if pred_key not in qa and error_key not in qa:
                raise ValueError("No selected QA model fields")
            if reference is not None:
                gold_question = reference[question_key]
                options = normalize_options(gold_question["options"])
                gold = normalize_answer(gold_question["answer"], options)
                qa.update({field: gold_question[field] for field in ("question", "index", "perception") if field in gold_question})
                qa["options"], qa["gold_answer"] = options, gold
            elif error_key in qa:
                # Older error records have no options or gold answer; they still count as failures.
                options, gold = {}, None
            else:
                options = normalize_options(qa["options"])
                gold = normalize_answer(qa["gold_answer"], options)
                qa["gold_answer"] = gold
            prediction = qa.get(pred_key)
            valid = error_key not in qa and isinstance(prediction, str) and prediction in options
            qa[f"is_valid({model_name})"] = valid
            qa[f"is_correct({model_name})"] = valid and prediction == gold
    if mode == "vad":
        if not any(model_name in row for row in rows):
            raise ValueError("No selected VAD model fields")
        summary = vad.compute_metrics(rows, model_name)
    else:
        summary = (single if mode == "single_qa" else pair).compute_summary(rows, model_name)
    updated["summary"] = summary
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--mode", required=True, choices=("single_qa", "pair_qa", "vad"))
    parser.add_argument("--output", type=Path, help="Default: update input in place")
    parser.add_argument("--gt", type=Path, help="Original input annotations for SHA256 verification after relocation")
    parser.add_argument("--model-name")
    args = parser.parse_args(argv)
    payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
    reference = args.gt
    if reference is None and payload.get("input_json"):
        source = Path(payload["input_json"])
        reference = next((path for path in (source, args.input.parent / source) if path.is_file()), None)
    validate_input_signature(payload, reference)
    records = json.loads(reference.read_text(encoding="utf-8-sig")) if reference else None
    scored = score_saved(payload, args.mode, args.model_name, gt_records=records,
                         gt_sha256=hashlib.sha256(reference.read_bytes()).hexdigest() if reference else None)
    output = args.output or args.input
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scored, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(scored["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
