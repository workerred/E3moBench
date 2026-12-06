from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import shutil
import uuid
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_single_video_qa as single
import run_pair_video_qa as pair
import run_single_video_emotion_summary as emotion
import run_single_video_vad_scoring as vad
from data_contract import validate_samples, resume_results
import run_all_tasks as runner
import argparse
import hashlib


@contextlib.contextmanager
def temporary_directory():
    root = Path(__file__).resolve().parent / ("test-work-" + uuid.uuid4().hex)
    root.mkdir()
    try:
        yield str(root)
    finally:
        shutil.rmtree(root)


def fixed_sample(task="evoked"):
    return {
        "id": 300, "sample_id": 7, "video": "7.mp4", "sample_video_name": "7.mp4",
        "gt_domain": task, "transcript": "Example transcript.",
        "final_VAD": {"valence": 6.2, "arousal": 4.3, "dominance": 5.1},
        "gt_dominant_emotion": "delight", "gt_ov_emotions": ["delight", "calm"],
    }


def single_sample(task="evoked"):
    return {
        **fixed_sample(task), "_qa_type": task,
        "qa_judge": {"index": 1, "question": "Is the emotion calm?", "options": {"A": "True", "B": "False"}, "answer": False},
        "qa_choose": {"index": 2, "question": "Which emotion?", "options": {"A": "calm", "B": "delight"}, "answer": "B"},
    }


def pair_sample(task="evoked"):
    return {
        "_qa_type": task,
        "video_a": {"sample_id": 7, "video": "7.mp4", "transcript": "Transcript A"},
        "video_b": {"sample_id": 8, "video": "8.mp4", "transcript": "Transcript B"},
        "qa_judge": {"index": 1, "question": "Are both calm?", "options": ["True", "False"], "answer": False},
        "qa_choose": {"index": 2, "question": "Which is calmer?", "options": {"A": "Video A", "B": "Video B", "C": "Both", "D": "Neither"}, "answer": "A"},
    }


class DataContracts(unittest.TestCase):
    def test_release_flat_paths_and_inferred_video_directories(self):
        with temporary_directory() as folder:
            root = Path(folder)
            for domain in ("evoked", "expressed"):
                for suffix in ("QA_results_all_corrected", "pair_QA_results_all_corrected", "merged_gt_fixed"):
                    (root / f"{domain}_{suffix}.json").touch()
            args = argparse.Namespace(data_root=folder, evoked_video_dir=None, expressed_video_dir=None,
                                      output_dir=folder, model_path="/path/to/model", max_samples=None, resume=True)
            commands = runner.build_commands(args)
            self.assertEqual(len(commands), 8)
            for command in commands:
                domain = command[command.index("--task") + 1]
                self.assertEqual(Path(command[command.index("--input-json") + 1]).parent, root)
                self.assertEqual(Path(command[command.index("--video-dir") + 1]), root / f"{domain}_merged")
            for module in (single, pair, emotion, vad):
                paths = module.resolve_runtime_paths(module.parse_args(["--task", "evoked", "--input-json", str(root / "input.json")]))
                self.assertEqual(paths["video_dir"], root / "evoked_merged")

    def test_changed_or_unsigned_input_cannot_resume(self):
        with temporary_directory() as folder:
            source = Path(folder) / "input.json"
            source.write_text("[]", encoding="utf-8")
            signed = {"results": [{"sample_id": 0}], "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            self.assertEqual(len(resume_results(signed, "evoked", "test", source)), 1)
            source.write_text("[{}]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sha256"):
                resume_results(signed, "evoked", "test", source)
            with self.assertRaisesRegex(ValueError, "sha256"):
                resume_results({"results": [{"sample_id": 0}]}, "evoked", "test", source)

    def test_question_metadata_and_signature_preserved(self):
        for module in (single, pair):
            qa = {"index": 10, "perception": "arousal", "question": "Which?", "options": {"A": "one"}, "answer": "A"}
            result = module.build_question_result(qa, "A", "A", "test")
            self.assertEqual(result.get("index"), 10)
            self.assertEqual(result.get("perception"), "arousal")
        with temporary_directory() as folder:
            source = Path(folder) / "input.json"
            source.write_text("[]", encoding="utf-8")
            for module in (single, pair, emotion, vad):
                self.assertEqual(module.build_payload([], "evoked", "test", source, Path(folder)).get("input_sha256"), hashlib.sha256(source.read_bytes()).hexdigest())

    def test_conflicting_legacy_anchor_rejected(self):
        sample = fixed_sample()
        sample.update(anchor_type="golden_anchor", golden_emotions_compact=["anger"], dominant_DEC_final="anger")
        with temporary_directory() as folder:
            source = Path(folder) / "data.json"
            source.write_text(json.dumps([sample]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "release"):
                emotion.load_samples(source, "evoked")

    def test_qa_failure_keeps_question_categories(self):
        for module, sample in ((single, single_sample()), (pair, pair_sample())):
            for key in ("qa_judge", "qa_choose"):
                sample[key]["perception"] = "emotion"
            with temporary_directory() as folder:
                root = Path(folder)
                source, output = root / "input.json", root / "out.json"
                source.write_text(json.dumps([sample]), encoding="utf-8")
                (root / "7.mp4").touch()
                (root / "8.mp4").touch()
                with patch.object(module, "create_inference_runtime", return_value={}), patch.object(module, "generate_model_answer", side_effect=RuntimeError("failed")), contextlib.redirect_stdout(io.StringIO()):
                    module.main(["--task", "evoked", "--input-json", str(source), "--video-dir", str(root), "--output-json", str(output), "--model-name", "test"])
                result = json.loads(output.read_text(encoding="utf-8"))["results"][0]
                for key in ("qa_judge", "qa_choose"):
                    self.assertEqual(result[key].get("index"), sample[key]["index"])
                    self.assertEqual(result[key].get("perception"), "emotion")

    def test_all_prompts_exclude_annotation_secrets(self):
        secret = "ANNOTATION_SECRET_MUST_NOT_ENTER_PROMPT"
        for task in ("evoked", "expressed"):
            for module, sample in ((single, single_sample(task)), (pair, pair_sample(task)), (emotion, fixed_sample(task)), (vad, fixed_sample(task))):
                sample.update(causal_reasoning=secret, reference_vad=secret, category=secret,
                              gt_dominant_emotion=secret, gt_ov_emotions=[secret], final_VAD=secret)
                if module in (single, pair):
                    prompts = [module.build_prompt(sample, key, task) for key in ("qa_judge", "qa_choose")]
                elif module is vad:
                    prompts = [module.build_dimension_prompt(sample, task, key) for key in ("valence", "arousal", "dominance")]
                else:
                    prompts = [module.build_prompt(sample, task)]
                for prompt in prompts:
                    self.assertNotIn(secret, prompt)

    def test_validation_rejects_missing_video_and_wrong_domain(self):
        with temporary_directory() as folder:
            with self.assertRaises(ValueError):
                validate_samples([fixed_sample()], "vad", "evoked", Path(folder))
            with self.assertRaises(ValueError):
                validate_samples([fixed_sample()], "vad", "expressed")

    def test_emotion_failure_is_saved_and_returns_failure(self):
        with temporary_directory() as folder:
            root = Path(folder)
            source, output = root / "input.json", root / "output.json"
            source.write_text(json.dumps([fixed_sample()]), encoding="utf-8")
            (root / "7.mp4").touch()
            with patch.object(emotion, "create_inference_runtime", return_value={}), patch.object(emotion, "generate_model_answer_for_sample", side_effect=RuntimeError("decode failed")), contextlib.redirect_stdout(io.StringIO()):
                status = emotion.main(["--task", "evoked", "--input-json", str(source), "--video-dir", str(root), "--output-json", str(output), "--model-name", "test"])
            self.assertEqual(status, 1)
            self.assertIn("error(test)", json.loads(output.read_text(encoding="utf-8"))["results"][0])

    def test_qa_prompts_cover_both_domains_and_questions(self):
        for task in ("evoked", "expressed"):
            for module, sample in ((single, single_sample(task)), (pair, pair_sample(task))):
                for key in ("qa_judge", "qa_choose"):
                    with self.subTest(task=task, module=module.__name__, key=key):
                        prompt = module.build_prompt(sample, key, task)
                        self.assertIn(task.upper(), prompt)
                        self.assertIn(sample[key]["question"], prompt)

    def test_fixed_emotion_file_uses_gt_domain(self):
        with temporary_directory() as folder:
            path = Path(folder) / "data.json"
            path.write_text(json.dumps([fixed_sample()]), encoding="utf-8")
            self.assertEqual(len(emotion.load_samples(path, "evoked")), 1)
            with self.assertRaises(ValueError):
                emotion.load_samples(path, "expressed")

    def test_emotion_output_preserves_final_ground_truth(self):
        sample = fixed_sample()
        parsed = emotion.parse_model_output("[Detailed Reasoning]: Test\n[Dominant Emotion]: calm\n[All Emotions]: calm")
        record = emotion.build_result_record(sample, "raw", parsed, "evoked", "test")
        for key in ("gt_domain", "gt_dominant_emotion", "gt_ov_emotions", "final_VAD"):
            self.assertEqual(record.get(key), sample[key])
        self.assertNotIn("gt_dominant_emotion", emotion.build_prompt(sample, "evoked"))

    def test_all_entries_validate_without_loading_model(self):
        for task in ("evoked", "expressed"):
            for module, sample, loader in (
                (single, single_sample(task), "create_inference_runtime"),
                (pair, pair_sample(task), "create_inference_runtime"),
                (emotion, fixed_sample(task), "create_inference_runtime"),
                (vad, fixed_sample(task), "create_vad_inference_runtime"),
            ):
                with self.subTest(task=task, module=module.__name__), temporary_directory() as folder:
                    root = Path(folder)
                    path = root / "data.json"
                    path.write_text(json.dumps([sample]), encoding="utf-8")
                    (root / "7.mp4").touch()
                    (root / "8.mp4").touch()
                    output = root / "output.json"
                    args = ["--task", task, "--input-json", str(path), "--video-dir", str(root), "--output-json", str(output), "--dry-run"]
                    with patch.object(module, loader, side_effect=AssertionError("Model should not load")), contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(module.main(args), 0)
                    self.assertFalse(output.exists())

    def test_pair_boolean_list_maps_to_option_letter(self):
        for task in ("evoked", "expressed"):
            qa = pair_sample(task)["qa_judge"]
            self.assertEqual(pair.normalize_gold_answer(qa["answer"], pair.normalize_options(qa["options"])), "B")

    def test_pair_text_answer_maps_to_letter(self):
        self.assertEqual(pair.normalize_gold_answer("Both", {"A": "Video A", "B": "Video B", "C": "Both", "D": "Neither"}), "C")
        self.assertEqual(pair.normalize_gold_answer("Neither", {"A": "Video A", "B": "Video B", "C": "Both", "D": "Neither"}), "D")

    def test_null_correct_option_recovers_from_fixed_reference(self):
        with temporary_directory() as folder:
            root = Path(folder)
            (root / "fixed").mkdir()
            (root / "qa_repair_outputs").mkdir()
            reference = root / "fixed" / "evoked_merged_gt_fixed_deduplicated.json"
            reference.write_text(json.dumps([fixed_sample()]), encoding="utf-8")
            sample = single_sample()
            sample["qa_choose"]["options"]["B"] = None
            source = root / "qa_repair_outputs" / "evoked_QA_results_all_corrected_deduplicated.json"
            original_text = json.dumps([sample])
            source.write_text(original_text, encoding="utf-8")
            loaded = single.load_samples(source, "evoked")
            self.assertEqual(loaded[0]["qa_choose"]["options"]["B"], "delight")
            self.assertEqual(source.read_text(encoding="utf-8"), original_text)

    def test_qa_resume_retries_errors(self):
        for module, sample, id_key in ((single, single_sample(), "sample_id"), (pair, pair_sample(), "pair_key")):
            with self.subTest(module=module.__name__), temporary_directory() as folder:
                root = Path(folder)
                path = root / "input.json"
                path.write_text(json.dumps([sample]), encoding="utf-8")
                (root / "7.mp4").touch()
                (root / "8.mp4").touch()
                out = root / "output.json"
                identifier = sample["sample_id"] if module is single else module.build_pair_key(sample)
                out.write_text(json.dumps({"input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "results": [{id_key: identifier, "qa_judge": {"error(test)": "interrupted"}, "qa_choose": {"error(test)": "interrupted"}}]}), encoding="utf-8")
                with patch.object(module, "create_inference_runtime", return_value={}), patch.object(module, "generate_model_answer", return_value="A") as generate, contextlib.redirect_stdout(io.StringIO()):
                    module.main(["--task", "evoked", "--input-json", str(path), "--video-dir", str(root), "--output-json", str(out), "--model-name", "test"])
                self.assertEqual(generate.call_count, 2)

    def test_all_task_loops_save_predictions_and_resume(self):
        for task in ("evoked", "expressed"):
            for module, sample, loader, predictor, response in (
                (single, single_sample(task), "create_inference_runtime", "generate_model_answer", "A"),
                (pair, pair_sample(task), "create_inference_runtime", "generate_model_answer", "A"),
                (emotion, fixed_sample(task), "create_inference_runtime", "generate_model_answer_for_sample", "[Detailed Reasoning]: Test\n[Dominant Emotion]: calm\n[All Emotions]: calm"),
                (vad, fixed_sample(task), "create_vad_inference_runtime", "score_sample_dimensions", {dimension: {"score": 5.0} for dimension in ("valence", "arousal", "dominance")}),
            ):
                with self.subTest(task=task, module=module.__name__), temporary_directory() as folder:
                    root = Path(folder)
                    source, output = root / "input.json", root / "output.json"
                    source.write_text(json.dumps([sample]), encoding="utf-8")
                    (root / "7.mp4").touch()
                    (root / "8.mp4").touch()
                    args = ["--task", task, "--input-json", str(source), "--video-dir", str(root), "--output-json", str(output), "--model-name", "test"]
                    with patch.object(module, loader, return_value={}), patch.object(module, predictor, return_value=response) as predict, contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(module.main(args), 0)
                        self.assertEqual(len(json.loads(output.read_text(encoding="utf-8"))["results"]), 1)
                        before = predict.call_count
                        self.assertGreater(before, 0)
                        self.assertEqual(module.main(args), 0)
                        self.assertEqual(predict.call_count, before)


if __name__ == "__main__":
    unittest.main()
