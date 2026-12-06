from __future__ import annotations
from copy import deepcopy
import hashlib
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_score_ov import work_directory


class SavedPerformance(unittest.TestCase):
    def test_qa_and_vad_reuse_existing_metrics(self):
        import score_performance as performance
        qa = {"options": {"A": "one", "B": "two"}, "gold_answer": "A", "pred_answer(Test)": "A", "is_valid(Test)": True, "is_correct(Test)": True}
        data = {"model_name": "Test", "results": [{"sample_id": 0, "qa_judge": qa, "qa_choose": qa}]}
        self.assertEqual(performance.score_saved(data, "single_qa")["summary"]["overall_accuracy"], 1)
        rows = [{"sample_id": i, "final_VAD": dict.fromkeys(("valence", "arousal", "dominance"), i),
                 "Test": {"vad_scores": dict.fromkeys(("valence", "arousal", "dominance"), i)}} for i in (1, 2, 3)]
        data = {"model_name": "Test", "results": rows}
        self.assertEqual(performance.score_saved(data, "vad")["summary"]["metrics"]["valence"]["plcc"], 1)
        with work_directory() as root:
            source, target = root / "input.json", root / "scored.json"
            source.write_text(json.dumps(data), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(performance.main([str(source), "--mode", "vad", "--output", str(target)]), 0)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["summary"]["metric_count"], 3)

    def test_stale_qa_flags_are_recomputed_in_both_modes(self):
        import score_performance as performance
        for mode in ("single_qa", "pair_qa"):
            qa = {"index": 1, "options": {"A": "one", "B": "two"}, "gold_answer": "A",
                  "pred_answer(Test)": "B", "is_valid(Test)": False, "is_correct(Test)": True}
            row = {"sample_id": 0, "pair_key": "0_1_1_2", "video_a_sample_id": 0, "video_b_sample_id": 1,
                   "qa_judge": deepcopy(qa), "qa_choose": {**qa, "index": 2, "pred_answer(Test)": "Z"}}
            data = {"model_name": "Test", "results": [row]}
            scored = performance.score_saved(data, mode)
            self.assertEqual(scored["summary"]["overall_accuracy"], 0)
            self.assertEqual(scored["summary"]["valid_response_rate"], .5)
            self.assertTrue(scored["results"][0]["qa_judge"]["is_valid(Test)"])
            self.assertFalse(scored["results"][0]["qa_judge"]["is_correct(Test)"])
            self.assertTrue(data["results"][0]["qa_judge"]["is_correct(Test)"])
            row["qa_judge"].update({"pred_answer(Test)": "A", "error(Test)": "failed"})
            self.assertEqual(performance.score_saved(data, mode)["summary"]["valid_response_rate"], 0)

    def test_explicit_qa_gt_overrides_wrong_saved_gold_by_stable_key(self):
        import score_performance as performance
        for mode in ("single_qa", "pair_qa"):
            qa = {"index": 1, "question": "Question", "options": {"A": "True", "B": "False"}, "answer": False}
            annotation = {"_qa_type": "evoked", "sample_id": 4, "sample_video_name": "4.mp4",
                          "video_a": {"sample_id": 4, "video": "4.mp4"}, "video_b": {"sample_id": 5, "video": "5.mp4"},
                          "qa_judge": deepcopy(qa), "qa_choose": {**qa, "index": 2}}
            question = {"index": 1, "options": qa["options"], "gold_answer": "A", "pred_answer(Test)": "B",
                        "is_correct(Test)": False, "is_valid(Test)": True}
            row = {"task": "evoked", "sample_id": 4, "sample_video_name": "4.mp4", "pair_key": "4_5_1_2",
                   "video_a_sample_id": 4, "video_b_sample_id": 5, "video_a_name": "4.mp4", "video_b_name": "5.mp4",
                   "qa_judge": deepcopy(question), "qa_choose": {**question, "index": 2}}
            data = {"task": "evoked", "model_name": "Test", "results": [row]}
            with work_directory() as root:
                source, gt, target = root / "input.json", root / "gt.json", root / "scored.json"
                gt.write_text(json.dumps([annotation]), encoding="utf-8")
                data["input_sha256"] = hashlib.sha256(gt.read_bytes()).hexdigest()
                source.write_text(json.dumps(data), encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    performance.main([str(source), "--mode", mode, "--gt", str(gt), "--output", str(target)])
                scored = json.loads(target.read_text(encoding="utf-8"))
                self.assertEqual(scored["summary"]["overall_accuracy"], 1)
                self.assertEqual(scored["results"][0]["qa_judge"]["gold_answer"], "B")
                if mode == "single_qa":
                    row["sample_video_name"] = "wrong.mp4"
                else:
                    row["video_b_name"] = "wrong.mp4"
                source.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "video"):
                    performance.main([str(source), "--mode", mode, "--gt", str(gt)])
                data["input_sha256"] = "changed"
                source.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "sha256"):
                    performance.main([str(source), "--mode", mode, "--gt", str(gt)])

    def test_duplicate_result_keys_rejected(self):
        import score_performance as performance
        qa = {"index": 1, "options": {"A": "one"}, "gold_answer": "A", "pred_answer(Test)": "A"}
        for mode in ("single_qa", "pair_qa", "vad"):
            row = {"sample_id": 0, "pair_key": "0_1_1_2", "video_a_sample_id": 0, "video_b_sample_id": 1,
                   "qa_judge": deepcopy(qa), "qa_choose": {**qa, "index": 2}, "Test": {"vad_scores": {}}}
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                performance.score_saved({"model_name": "Test", "results": [row, deepcopy(row)]}, mode)

    def test_qa_reference_ids_and_duplicates_are_checked(self):
        import score_performance as performance
        qa = {"index": 1, "question": "Q", "options": {"A": "one"}, "answer": "A"}
        annotation = {"sample_id": 7, "sample_video_name": "7.mp4", "qa_judge": deepcopy(qa), "qa_choose": {**qa, "index": 2}}
        saved = {"options": qa["options"], "gold_answer": "A", "pred_answer(Test)": "A"}
        data = {"model_name": "Test", "results": [{"sample_id": 8, "sample_video_name": "7.mp4", "qa_judge": deepcopy(saved), "qa_choose": deepcopy(saved)}]}
        with self.assertRaisesRegex(ValueError, "Missing annotation"):
            performance.score_saved(data, "single_qa", gt_records=[annotation])
        with self.assertRaisesRegex(ValueError, "Duplicate annotation"):
            performance.score_saved(data, "single_qa", gt_records=[annotation, deepcopy(annotation)])

    def test_signed_api_requires_original_annotation_hash(self):
        import score_performance as performance
        qa = {"options": {"A": "one"}, "gold_answer": "A", "pred_answer(Test)": "A"}
        row = {"sample_id": 0, "sample_video_name": "0.mp4", "qa_judge": deepcopy(qa), "qa_choose": deepcopy(qa)}
        annotation_qa = {"options": {"A": "one"}, "answer": "A"}
        annotations = [{"sample_id": 0, "sample_video_name": "0.mp4", "qa_judge": deepcopy(annotation_qa), "qa_choose": deepcopy(annotation_qa)}]
        data = {"model_name": "Test", "input_sha256": "original-annotation-hash", "results": [row]}
        with self.assertRaisesRegex(ValueError, "sha256"):
            performance.score_saved(data, "single_qa", gt_records=annotations)
        with self.assertRaisesRegex(ValueError, "sha256"):
            performance.score_saved(data, "single_qa", gt_records=annotations, gt_sha256="different-annotation-hash")
        self.assertEqual(performance.score_saved(data, "single_qa", gt_records=annotations, gt_sha256="original-annotation-hash")["summary"]["overall_accuracy"], 1)

    def test_runner_optionally_scores_ov(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference_code"))
        import run_all_tasks as runner
        from unittest.mock import patch
        with patch.object(runner.subprocess, "run") as run:
            runner.main(["--data-root", "/path/to/data", "--score-ov"])
        scoring = [call.args[0] for call in run.call_args_list if "score_ov.py" in str(call.args[0])]
        self.assertEqual(len(scoring), 2)
        self.assertTrue(all("--gt" in command for command in scoring))

if __name__ == "__main__":
    unittest.main()
