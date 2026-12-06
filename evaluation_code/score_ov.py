"""Score E3mo-Bench OV predictions with F_VAD and five-wheel F_EW (stdlib only)."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

RESOURCES = Path(__file__).resolve().parent / "resources"
WHEELS = ("plutchik8", "parrott6", "shaver6", "geneva20", "russell8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reject_legacy_anchor(record: dict) -> None:
    for manual, standard in (("golden_emotions_compact", "gt_ov_emotions"),
                             ("dominant_DEC_final", "gt_dominant_emotion"), ("golden_vad", "final_VAD")):
        if record.get(manual) is not None and standard in record and record[manual] != record[standard]:
            raise ValueError("Conflicting legacy anchor GT; use huggingface_dataset_release annotations and rerun inference. Historical recognition scores are not comparable.")


def validate_input_signature(payload: dict, path: Path | None) -> None:
    signature = payload.get("input_sha256")
    if signature:
        if path is None or not path.is_file():
            raise ValueError("Cannot verify input_sha256; supply the original annotation file with --gt.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != signature:
            raise ValueError("input_sha256 differs from GT; predictions belong to another dataset revision. Rerun inference.")


def clean(token: str) -> str:
    value = " ".join(str(token).strip().lower().split())
    value = re.sub(r"^\[(dominant emotion|all emotions)\]\s*:?", "", value, flags=re.I)
    return re.sub(r"\s+", " ", value.strip(" \t\n\r.,;:!?'\"`()[]{}"))


def unique(items):
    return list(dict.fromkeys(item for item in items if item))


def terms(value: Any) -> list[str]:
    if isinstance(value, str):
        value = re.sub(r"\[(dominant emotion|all emotions)\]\s*:?", "", value, flags=re.I)
        value = re.split(r"[,;/\n]+", value)
    if not isinstance(value, list):
        return []
    return unique(clean(item) for item in value if isinstance(item, str))


def distance(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def harmonic(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def quantile(values: list[float], q: float) -> float:
    position = (len(values) - 1) * q
    left, right = math.floor(position), math.ceil(position)
    weight = position - left
    return values[left] * (1 - weight) + values[right] * weight


def sample_id(record: dict) -> int:
    value = record.get("sample_id")
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).isdigit():
        raise ValueError(f"Missing or invalid sample_id: {value!r}; id/new_index are not interchangeable.")
    return int(value)


def domain(record: dict, default: str | None = None) -> str:
    values = {record[key] for key in ("task", "gt_domain", "_qa_type") if record.get(key)}
    if len(values) > 1:
        raise ValueError("Conflicting emotion domains in a record")
    result = next(iter(values), default or "unspecified")
    if default and result != default:
        raise ValueError("Record domain differs from the input JSON domain")
    return result


class OVScorer:
    def __init__(self, resources_dir: Path = RESOURCES) -> None:
        root = Path(resources_dir)
        paths = [root / "merged_ov_emotions_strict.json", root / "emotion_wheels/emotion_alias_map.json"]
        paths += [root / "emotion_wheels" / f"{name}_mapping.json" for name in WHEELS]
        self.resource_hashes = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        alias = read_json(paths[1])
        normalize = lambda text: " ".join(str(text).strip().lower().split())
        self.aliases = {normalize(k): normalize(v) for k, v in alias["manual_alias_to_canonical"].items() if v}
        self.variants = {normalize(k): normalize(v) for k, v in alias["strict_variant_to_canonical"].items() if v}
        self.mappings = {name: read_json(root / "emotion_wheels" / f"{name}_mapping.json")["canonical_to_sector"] for name in WHEELS}
        vectors = {}
        for group in read_json(paths[0])["emotion_groups"]:
            if group.get("vad"):
                vector = tuple(float(group["vad"][key]) for key in ("valence", "arousal", "dominance"))
                if not all(math.isfinite(v) for v in vector):
                    raise ValueError("Non-finite lexicon VAD")
                vectors[clean(group["key"])] = vector
        if len(vectors) < 2:
            raise ValueError("Strict lexicon needs at least two VAD vectors")
        count = len(vectors)
        self.mean = tuple(sum(v[i] for v in vectors.values()) / count for i in range(3))
        variances = [sum((v[i] - self.mean[i]) ** 2 for v in vectors.values()) / count for i in range(3)]
        self.std = tuple(math.sqrt(v) if v > 0 else 1.0 for v in variances)
        self.z_vad = {key: tuple((v[i] - self.mean[i]) / self.std[i] for i in range(3)) for key, v in vectors.items()}
        z = list(self.z_vad.values())
        distances = sorted(distance(z[i], z[j]) for i in range(count) for j in range(i + 1, count))
        self.tau = quantile(distances, .10) or .25
        self.sigma = quantile(distances, .25) or 1.0
        self.gamma, self.beta = 2.0, .3

    def canonicalize(self, words: list[str]) -> tuple[list[str], list[str]]:
        mapped, unknown = [], []
        for word in words:
            term = clean(word)
            canonical = self.variants.get(term) or self.aliases.get(term)
            (mapped if canonical else unknown).append(canonical or term)
        return unique(mapped), unique(unknown)

    def compress(self, words: list[str]) -> tuple[list[str], list[list[str]]]:
        visited, clusters = set(), []
        for word in words:
            if word in visited:
                continue
            stack, cluster = [word], []
            visited.add(word)
            while stack:
                current = stack.pop()
                cluster.append(current)
                for other in words:
                    if other not in visited and distance(self.z_vad[current], self.z_vad[other]) <= self.tau:
                        visited.add(other)
                        stack.append(other)
            clusters.append(cluster)
        # Preserve traversal order for medoid ties, exactly as in the original implementation.
        medoids = [min(cluster, key=lambda word: sum(distance(self.z_vad[word], self.z_vad[other]) for other in cluster) / len(cluster)) for cluster in clusters]
        return medoids, clusters

    def coverage(self, source: list[str], target: list[str]) -> float:
        if not source or not target:
            return 0.0
        def similarity(a, b):
            d = distance(self.z_vad[a], self.z_vad[b])
            return math.exp(-(d ** 2) / (2 * self.sigma ** 2)) ** self.gamma
        return sum(max(similarity(a, b) for b in target) for a in source) / len(source)

    @staticmethod
    def parse(record: dict, fields: tuple[str, str, str]) -> dict:
        dominant_field, emotions_field, raw_field = fields
        dominant_raw = record.get(dominant_field)
        emotions_raw = record.get(emotions_field)
        def contaminated(value):
            values = value if isinstance(value, list) else [value]
            return any(isinstance(text, str) and re.search(r"\[(?:detailed reasoning|dominant emotion|all emotions)\]|(?m:^\s*Detailed Reasoning\s*:)", text, re.I) for text in values)
        bad_dominant, bad_emotions = contaminated(dominant_raw), contaminated(emotions_raw)
        dominant = clean(dominant_raw) if isinstance(dominant_raw, str) else ""
        emotions = terms(emotions_raw)
        if bad_dominant:
            dominant = ""
        if bad_emotions:
            emotions = []
        source = "fields"
        if not dominant or not emotions or bad_dominant or bad_emotions:
            raw = record.get(raw_field) or ""
            if not isinstance(raw, str):
                raise ValueError("raw output must be text")
            # Stop at any section heading; never harvest words from reasoning.
            pattern = r"\[([^\]\n]+)\]\s*:?|(?m:^\s*(Detailed Reasoning|Dominant Emotion|All Emotions)\s*:)"
            matches = list(re.finditer(pattern, raw, re.I))
            blocks = {}
            for i, match in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
                blocks[(match.group(1) or match.group(2)).lower()] = raw[match.end():end].strip()
            raw_dominant = clean(blocks.get("dominant emotion", ""))
            raw_emotions = terms(blocks.get("all emotions", ""))
            if raw_dominant or raw_emotions:
                dominant, emotions = raw_dominant or dominant, raw_emotions or emotions
                source = "raw_output_fallback"
            elif bad_dominant or bad_emotions:
                source = "contaminated_fields_without_raw_answer"
        injected = bool(dominant and dominant not in emotions)
        if injected:
            emotions = [dominant] + emotions
        return {"dominant": dominant or None, "emotions": emotions, "source": source, "dominant_injected": injected}

    def score_terms(self, predicted: list[str], gold: list[str]) -> dict:
        pred, pred_unknown = self.canonicalize(predicted)
        gt, gt_unknown = self.canonicalize(gold)
        wheels = {}
        for name, mapping in self.mappings.items():
            p, g = {mapping[t] for t in pred if t in mapping}, {mapping[t] for t in gt if t in mapping}
            precision = len(p & g) / len(p) if p else 0.0
            recall = len(p & g) / len(g) if g else 0.0
            wheels[name] = {"precision": precision, "recall": recall, "f1": harmonic(precision, recall), "pred_groups": sorted(p), "gt_groups": sorted(g)}
        pred_vad, gt_vad = [t for t in pred if t in self.z_vad], [t for t in gt if t in self.z_vad]
        p, pc = self.compress(pred_vad)
        g, gc = self.compress(gt_vad)
        precision, recall = self.coverage(p, g), self.coverage(g, p)
        f = harmonic(precision, recall)
        factor = (min(len(p), len(g)) / max(len(p), len(g))) ** self.beta if p and g else 0.0
        return {
            "F_EW": sum(item["f1"] for item in wheels.values()) / len(WHEELS), "F_VAD": f * factor,
            "canonical_prediction": pred, "canonical_gt": gt, "unmapped_prediction": pred_unknown, "unmapped_gt": gt_unknown,
            "wheels": wheels,
            "vad": {"P_vad": precision, "R_vad": recall, "F_vad": f, "cardinality_factor": factor,
                    "pred_clusters": pc, "gt_clusters": gc, "pred_reduced": p, "gt_reduced": g,
                    "unmapped_prediction": unique(pred_unknown + [t for t in pred if t not in self.z_vad]),
                    "unmapped_gt": unique(gt_unknown + [t for t in gt if t not in self.z_vad])},
        }

    def score_payload(self, payload: dict, gt_records: list[dict] | None = None, model_name: str | None = None,
                      fields: tuple[str, str, str] | None = None, gt_sha256: str | None = None) -> dict:
        if gt_records is not None and payload.get("input_sha256") and gt_sha256 != payload["input_sha256"]:
            raise ValueError("External GT input_sha256 missing or differs; supply the SHA256 of the original annotation JSON.")
        updated = deepcopy(payload)
        rows = updated.get("results")
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Expected a nonempty results array")
        default_domain = domain(payload)
        default_domain = None if default_domain == "unspecified" else default_domain
        model_name = model_name or payload.get("model_name")
        if fields is None:
            if not model_name:
                models = {match.group(1) for row in rows for key in row if (match := re.fullmatch(r"(?:all_emotions|dominant_emotion|raw_output|error)\((.+)\)", key))}
                if len(models) > 1:
                    raise ValueError("Multiple model fields; supply --model-name")
                model_name = next(iter(models), None)
            suffix = f"({model_name})" if model_name else ""
            fields = tuple(key + suffix for key in ("dominant_emotion", "all_emotions", "raw_output"))
        gt_by_key = {}
        if gt_records is not None:
            if not isinstance(gt_records, list):
                raise ValueError("GT must be a JSON array")
            for gt in gt_records:
                reject_legacy_anchor(gt)
                key = (domain(gt, default_domain), sample_id(gt))
                if key in gt_by_key:
                    raise ValueError(f"Duplicate GT key {key}")
                gt_by_key[key] = gt
        seen, parse_stats, unknown_pred, unknown_gt = set(), Counter(), Counter(), Counter()
        for row in rows:
            reject_legacy_anchor(row)
            has_error = "error" in row or (bool(model_name) and f"error({model_name})" in row)
            if not any(field in row for field in fields) and not has_error:
                raise ValueError(f"No selected prediction fields for sample_id={row.get('sample_id')}; check --model-name or field overrides")
            key = (domain(row, default_domain), sample_id(row))
            if key in seen:
                raise ValueError(f"Duplicate prediction key {key}")
            seen.add(key)
            reference = gt_by_key.get(key) if gt_records is not None else row
            if reference is None or "gt_ov_emotions" not in reference:
                raise ValueError(f"Missing GT for {key}; supply --gt with the matching fixed JSON")
            gold = reference["gt_ov_emotions"]
            if not isinstance(gold, list) or any(not isinstance(t, str) for t in gold):
                raise ValueError(f"GT emotions must be a string list for {key}")
            if gt_records is not None:
                for name in ("sample_video_name", "video"):
                    predicted_video = row.get("sample_video_name", row.get("video"))
                    if predicted_video and reference.get(name) and predicted_video != reference[name]:
                        raise ValueError(f"GT/video mismatch for {key}")
                if "gt_ov_emotions" in row and row["gt_ov_emotions"] != gold:
                    raise ValueError(f"Embedded GT conflicts with --gt for {key}")
            parsing = ({"dominant": None, "emotions": [], "source": "execution_error", "dominant_injected": False}
                       if has_error else self.parse(row, fields))
            details = self.score_terms(parsing["emotions"], gold)
            row["F_VAD"], row["F_EW"] = details.pop("F_VAD"), details.pop("F_EW")
            row["ov_evaluation"] = {"parsing": parsing, "gt_ov_emotions": gold, **details}
            parse_stats[parsing["source"]] += 1
            unknown_pred.update(details["unmapped_prediction"])
            unknown_gt.update(details["unmapped_gt"])
        n = len(rows)
        updated.setdefault("summary", {})["ov_evaluation"] = {
            "sample_count": n, "mean_F_VAD": sum(row["F_VAD"] for row in rows) / n,
            "mean_F_EW": sum(row["F_EW"] for row in rows) / n,
            "averaging": "macro over every input result; empty/failed predictions remain in denominator",
            "gt_source": "external" if gt_records is not None else "embedded",
            "gt_records_without_prediction": len(set(gt_by_key) - seen) if gt_records is not None else None,
            "empty_prediction_count": sum(not row["ov_evaluation"]["parsing"]["emotions"] for row in rows),
            "empty_mapped_prediction_count": sum(not row["ov_evaluation"]["canonical_prediction"] for row in rows),
            "empty_mapped_gt_count": sum(not row["ov_evaluation"]["canonical_gt"] for row in rows),
            "model_name": model_name, "prediction_fields": list(fields), "parse_stats": dict(parse_stats),
            "unmapped_prediction_counts": dict(unknown_pred.most_common()), "unmapped_gt_counts": dict(unknown_gt.most_common()),
            "wheel_mean_F1": {name: sum(row["ov_evaluation"]["wheels"][name]["f1"] for row in rows) / n for name in WHEELS},
            "parameters": {"tau_dup": self.tau, "sigma_s": self.sigma, "gamma": self.gamma, "beta": self.beta,
                           "vad_mean": self.mean, "vad_population_std": self.std, "strict_vad_terms": len(self.z_vad)},
            "resource_sha256": self.resource_hashes,
        }
        return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="OV inference JSON; defaults to in-place annotation.")
    parser.add_argument("--output", type=Path, help="Write a separate scored JSON instead.")
    parser.add_argument("--gt", type=Path, help="Matching fixed GT JSON, for old outputs without embedded GT.")
    parser.add_argument("--resources", type=Path, default=RESOURCES)
    parser.add_argument("--model-name", help="Select model-suffixed prediction fields.")
    parser.add_argument("--dominant-field")
    parser.add_argument("--all-emotions-field")
    parser.add_argument("--raw-output-field")
    args = parser.parse_args(argv)
    payload = read_json(args.input)
    if isinstance(payload, list):
        payload = {"results": payload}
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object with results or a sample array")
    gt_path = args.gt
    if gt_path is None and (payload.get("input_sha256") or not all("gt_ov_emotions" in row for row in payload.get("results", []))):
        source_path = Path(payload.get("input_json") or "/path/to/data/fixed/GT.json")
        candidates = [source_path] if source_path.is_absolute() else [args.input.parent / source_path, source_path]
        gt_path = next((path for path in candidates if path.is_file()), None)
    validate_input_signature(payload, gt_path)
    fields = None
    explicit = (args.dominant_field, args.all_emotions_field, args.raw_output_field)
    if any(explicit):
        if not all(explicit):
            parser.error("Set all three field override flags together")
        fields = explicit
    scorer = OVScorer(args.resources)
    scored = scorer.score_payload(payload, gt_records=read_json(gt_path) if gt_path else None, model_name=args.model_name, fields=fields,
                                  gt_sha256=hashlib.sha256(gt_path.read_bytes()).hexdigest() if gt_path else None)
    summary = scored["summary"]["ov_evaluation"]
    summary["gt_file"] = gt_path.name if gt_path else None
    if gt_path:
        summary["gt_sha256"] = hashlib.sha256(gt_path.read_bytes()).hexdigest()
    output = args.output or args.input
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(scored, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"samples: {summary['sample_count']}")
    print(f"mean_F_VAD: {summary['mean_F_VAD']:.10f} ({summary['mean_F_VAD'] * 100:.4f}%)")
    print(f"mean_F_EW: {summary['mean_F_EW']:.10f} ({summary['mean_F_EW'] * 100:.4f}%)")
    print(f"Wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
