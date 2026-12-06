from __future__ import annotations

import contextlib
import io
import hashlib
import json
from pathlib import Path
import shutil
import sys
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_ov as ov


@contextlib.contextmanager
def work_directory():
    root = Path(__file__).resolve().parent / ("test-work-" + uuid.uuid4().hex)
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root)


def payload(emotions=None, gt=None):
    return {"task": "evoked", "model_name": "Example", "summary": {"original": 123}, "results": [{
        "sample_id": 7, "sample_video_name": "7.mp4", "gt_domain": "evoked",
        "gt_ov_emotions": ["calm"] if gt is None else gt,
        "dominant_emotion(Example)": "calm" if emotions is None else (emotions[0] if emotions else ""),
        "all_emotions(Example)": ["calm"] if emotions is None else emotions,
    }]}


class OVScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = ov.OVScorer()

    def score(self, data, **kwargs):
        return self.scorer.score_payload(data, **kwargs)

    def test_legacy_anchor_conflicts_rejected(self):
        data = payload()
        data["results"][0]["golden_emotions_compact"] = ["angry"]
        with self.assertRaisesRegex(ValueError, "release"):
            self.score(data)
        with self.assertRaisesRegex(ValueError, "release"):
            self.score(payload(), gt_records=data["results"])

    def test_signed_api_requires_matching_external_gt_hash(self):
        data = payload()
        data["input_sha256"] = "release-hash"
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.score(data, gt_records=payload()["results"])
        self.assertEqual(self.score(data, gt_records=payload()["results"], gt_sha256="release-hash")["results"][0]["F_VAD"], 1)

    def test_cli_signature_binds_explicit_gt(self):
        with work_directory() as root:
            source, gt = root / "prediction.json", root / "gt.json"
            gt.write_text(json.dumps(payload()["results"]), encoding="utf-8")
            data = payload()
            data["input_json"] = str(gt)
            data["input_sha256"] = hashlib.sha256(gt.read_bytes()).hexdigest()
            source.write_text(json.dumps(data), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ov.main([str(source), "--gt", str(gt)]), 0)
            gt.write_text(gt.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sha256"):
                ov.main([str(source), "--gt", str(gt)])

    def test_exact_match_and_original_fields_retained(self):
        data = payload()
        scored = self.score(data)
        row = scored["results"][0]
        self.assertAlmostEqual(row["F_VAD"], 1.0)
        self.assertAlmostEqual(row["F_EW"], 1.0)
        self.assertEqual(scored["summary"]["original"], 123)
        self.assertNotIn("F_VAD", data["results"][0])

    def test_alias_and_strict_variants(self):
        canonical, unmapped = self.scorer.canonicalize(["calmness", "CALM", "invented_xyz"])
        self.assertEqual(canonical, ["calm"])
        self.assertEqual(unmapped, ["invented_xyz"])
        for alias, canonical_term in self.scorer.aliases.items():
            if alias not in self.scorer.variants and canonical_term in self.scorer.z_vad:
                self.assertEqual(self.scorer.canonicalize([alias])[0], [canonical_term])
                break
        else:
            self.fail("Expected a manual alias distinct from strict variants")

    def test_empty_and_unknown_predictions_remain_zero_in_mean(self):
        data = payload()
        empty = payload([])["results"][0]
        empty["sample_id"] = 8
        empty["sample_video_name"] = "8.mp4"
        data["results"].append(empty)
        scored = self.score(data)
        self.assertEqual(scored["summary"]["ov_evaluation"]["sample_count"], 2)
        self.assertAlmostEqual(scored["summary"]["ov_evaluation"]["mean_F_VAD"], .5)
        unknown = self.score(payload(["invented_xyz"]))["results"][0]
        self.assertEqual(unknown["F_VAD"], 0)
        self.assertEqual(unknown["F_EW"], 0)

    def test_final_f_vad_includes_cardinality_factor(self):
        row = self.score(payload(["calm", "angry"], ["calm"]))["results"][0]
        details = row["ov_evaluation"]["vad"]
        self.assertAlmostEqual(row["F_VAD"], details["F_vad"] * details["cardinality_factor"])
        self.assertLess(details["cardinality_factor"], 1)

    def test_raw_fallback_stops_before_trailing_reasoning(self):
        data = payload([])
        data["results"][0]["raw_output(Example)"] = "[Dominant Emotion]: calm\n[All Emotions]: calm, sadness\n[Detailed Reasoning]: anger is mentioned here, fear too."
        row = self.score(data)["results"][0]
        self.assertEqual(row["ov_evaluation"]["parsing"]["emotions"], ["calm", "sadness"])

    def test_contaminated_structured_list_uses_raw_sections(self):
        data = payload()
        data["results"][0]["all_emotions(Example)"] = "calm\n[Detailed Reasoning]: anger, fear"
        data["results"][0]["raw_output(Example)"] = "[Dominant Emotion]: calm\n[All Emotions]: calm\n[Detailed Reasoning]: anger, fear"
        row = self.score(data)["results"][0]
        self.assertEqual(row["ov_evaluation"]["parsing"]["emotions"], ["calm"])
        self.assertEqual(row["F_VAD"], 1)

    def test_error_record_with_stale_fields_is_zero(self):
        data = payload()
        data["results"][0]["error(Example)"] = "decode failed"
        row = self.score(data)["results"][0]
        self.assertEqual(row["F_VAD"], 0)
        self.assertEqual(row["F_EW"], 0)

    def test_raw_only_model_suffix_can_be_detected(self):
        data = payload()
        del data["model_name"]
        row = data["results"][0]
        del row["dominant_emotion(Example)"]
        del row["all_emotions(Example)"]
        row["raw_output(Example)"] = "[Dominant Emotion]: calm\n[All Emotions]: calm"
        self.assertEqual(self.score(data)["results"][0]["F_VAD"], 1)

    def test_external_gt_by_id_not_row_number(self):
        data = payload()
        del data["results"][0]["gt_ov_emotions"]
        gt = [{"sample_id": 8, "sample_video_name": "8.mp4", "gt_domain": "evoked", "gt_ov_emotions": ["angry"]},
              {"sample_id": 7, "sample_video_name": "7.mp4", "gt_domain": "evoked", "gt_ov_emotions": ["calm"]}]
        self.assertAlmostEqual(self.score(data, gt_records=gt)["results"][0]["F_VAD"], 1)

    def test_missing_duplicate_or_conflicting_gt_fails(self):
        data = payload()
        data["results"].append(dict(data["results"][0]))
        with self.assertRaises(ValueError):
            self.score(data)
        missing = payload()
        del missing["results"][0]["gt_ov_emotions"]
        with self.assertRaises(ValueError):
            self.score(missing)
        with self.assertRaises(ValueError):
            self.score(payload(), gt_records=[{"sample_id": 7, "sample_video_name": "wrong.mp4", "gt_domain": "evoked", "gt_ov_emotions": ["calm"]}])

    def test_wrong_model_field_selection_does_not_silently_score_zero(self):
        with self.assertRaises(ValueError):
            self.score(payload(), model_name="WrongModel")

    def test_failed_prediction_with_gt_scores_zero(self):
        data = payload()
        row = data["results"][0]
        del row["dominant_emotion(Example)"]
        del row["all_emotions(Example)"]
        row["error(Example)"] = "decode failed"
        scored = self.score(data)
        self.assertEqual(scored["results"][0]["F_VAD"], 0)
        self.assertEqual(scored["summary"]["ov_evaluation"]["sample_count"], 1)

    def test_cli_inplace_and_alternate_output(self):
        with work_directory() as root:
            source = root / "prediction.json"
            source.write_text(json.dumps(payload()), encoding="utf-8")
            before = source.read_bytes()
            target = root / "scored.json"
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(ov.main([str(source), "--output", str(target)]), 0)
            self.assertEqual(source.read_bytes(), before)
            self.assertIn("mean_F_VAD", stream.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ov.main([str(source)]), 0)
            self.assertIn("F_VAD", json.loads(source.read_text(encoding="utf-8"))["results"][0])


if __name__ == "__main__":
    unittest.main()
