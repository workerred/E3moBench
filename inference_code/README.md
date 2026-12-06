# 🔍 E³mo-Bench Inference

Reference **Qwen2.5-Omni** inference for both `evoked` and `expressed` emotions.

[Project home](../README.md) · [Dataset](../docs/DATASET.md) · [Evaluation](../evaluation_code/README.md)

## 🛠️ Environment

Use Python 3.10+, CUDA-compatible PyTorch, and FFmpeg. The reference loader uses BF16 and FlashAttention 2. See the [Qwen2.5-Omni setup guide](https://huggingface.co/Qwen/Qwen2.5-Omni-7B#quickstart).

```bash
python -m pip install "git+https://github.com/huggingface/transformers@v4.51.3-Qwen2.5-Omni-preview" accelerate
python -m pip install "qwen-omni-utils[decord]"
python -m pip install flash-attn --no-build-isolation
```

## 📋 Tasks and Inputs

Download [E³mo-Bench](https://huggingface.co/datasets/Workerred/E3mo-Bench) and keep the [dataset directory structure](../docs/DATASET.md). Replace `{domain}` with `evoked` or `expressed`.

| Task | Entry point | Input file |
|---|---|---|
| Single-video perception | `run_single_video_qa.py` | `{domain}_QA.json` |
| Video-pair perception | `run_pair_video_qa.py` | `{domain}_pair_QA.json` |
| OV emotion recognition | `run_single_video_emotion_summary.py` | `{domain}_information.json` |
| VAD assessment | `run_single_video_vad_scoring.py` | `{domain}_information.json` |

## 🚀 Run Inference

Run these commands from the **repository root**, replacing `/path/to/...` with your own paths. The examples cover evoked emotions; replace `evoked` with `expressed` throughout to evaluate the other perspective.

```bash
# Single-video perception
python inference_code/run_single_video_qa.py \
  --task evoked --input-json /path/to/dataset/evoked_QA.json \
  --video-dir /path/to/dataset/evoked_videos \
  --model-path /path/to/models/qwen2.5-omni \
  --output-json /path/to/outputs/evoked_single_qa.json

# Video-pair perception
python inference_code/run_pair_video_qa.py \
  --task evoked --input-json /path/to/dataset/evoked_pair_QA.json \
  --video-dir /path/to/dataset/evoked_videos \
  --model-path /path/to/models/qwen2.5-omni \
  --output-json /path/to/outputs/evoked_pair_qa.json

# OV emotion recognition
python inference_code/run_single_video_emotion_summary.py \
  --task evoked --input-json /path/to/dataset/evoked_information.json \
  --video-dir /path/to/dataset/evoked_videos \
  --model-path /path/to/models/qwen2.5-omni \
  --output-json /path/to/outputs/evoked_emotion_summary.json

# VAD assessment
python inference_code/run_single_video_vad_scoring.py \
  --task evoked --input-json /path/to/dataset/evoked_information.json \
  --video-dir /path/to/dataset/evoked_videos \
  --model-path /path/to/models/qwen2.5-omni \
  --output-json /path/to/outputs/evoked_vad.json
```

Run all four commands for each perspective to cover the full benchmark.

## ⚙️ Useful Options

- `--dry-run`: check inputs and video paths without loading a model.
- `--max-samples 2`: run a small inference sample.
- `--no-resume`: start fresh; completed predictions are otherwise reused.
- `--help`: show all arguments for an entry point.

Outputs are JSON files. QA accuracy and VAD correlations are included in their summaries; OV outputs are scored with the [evaluation scripts](../evaluation_code/README.md). Use separate output files for different models and rerun inference if the input annotations change.

To use another model architecture, adapt the loader and processor in `utils.py` while preserving the task inputs and output fields.

