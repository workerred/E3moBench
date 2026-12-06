"""Run the four entry points for both domains with one set of masked path settings."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def build_commands(args: argparse.Namespace) -> list[list[str]]:
    scripts = Path(__file__).resolve().parent
    commands = []
    for domain in ("evoked", "expressed"):
        video_dir = str(getattr(args, f"{domain}_video_dir") or Path(args.data_root) / f"{domain}_merged")
        for script, relative, output in (
            ("run_single_video_qa.py", f"qa_repair_outputs/{domain}_QA_results_all_corrected_deduplicated.json", f"{domain}_single_qa.json"),
            ("run_pair_video_qa.py", f"qa_repair_outputs/{domain}_pair_QA_results_all_corrected_deduplicated.json", f"{domain}_pair_qa.json"),
            ("run_single_video_emotion_summary.py", f"fixed/{domain}_merged_gt_fixed_deduplicated.json", f"{domain}_emotion_summary.json"),
            ("run_single_video_vad_scoring.py", f"fixed/{domain}_merged_gt_fixed_deduplicated.json", f"{domain}_vad.json"),
        ):
            legacy_path = Path(args.data_root) / relative
            flat_path = Path(args.data_root) / Path(relative).name.replace("_deduplicated", "")
            nested_path = legacy_path.with_name(flat_path.name)
            input_path = next((path for path in (flat_path, nested_path, legacy_path) if path.is_file()), flat_path)
            command = [sys.executable, "-B", str(scripts / script), "--task", domain,
                       "--input-json", str(input_path), "--video-dir", video_dir,
                       "--output-json", str(Path(args.output_dir) / output), "--model-path", args.model_path]
            if args.max_samples is not None:
                command += ["--max-samples", str(args.max_samples)]
            if not args.resume:
                command += ["--no-resume"]
            commands.append(command)
    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/path/to/data", help="Flat release root or legacy root containing fixed/ and qa_repair_outputs/.")
    parser.add_argument("--evoked-video-dir", default=None)
    parser.add_argument("--expressed-video-dir", default=None)
    parser.add_argument("--model-path", default="/path/to/models/qwen2.5-omni")
    parser.add_argument("--output-dir", default="/path/to/outputs")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--score-ov", action="store_true", help="Score both OV outputs with the matching input GT after inference; QA/VAD metrics are already saved.")
    args = parser.parse_args(argv)
    commands = build_commands(args)
    # Check all eight datasets before starting any expensive GPU inference.
    for command in commands:
        subprocess.run(command + ["--dry-run"], check=True)
    if not args.dry_run:
        for command in commands:
            subprocess.run(command, check=True)
        if args.score_ov:
            scorer = Path(__file__).resolve().parents[1] / "evaluation_code" / "score_ov.py"
            for command in commands:
                if Path(command[2]).name == "run_single_video_emotion_summary.py":
                    subprocess.run([sys.executable, "-B", str(scorer), command[command.index("--output-json") + 1],
                                    "--gt", command[command.index("--input-json") + 1]], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
