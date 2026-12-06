# 📊 E³mo-Bench Evaluation

Score saved predictions using **Python 3.10+**, without model weights or additional packages. Keep both `evaluation_code/` and `inference_code/` in the repository.

[Project home](../README.md) · [Dataset](../docs/DATASET.md) · [Inference](../inference_code/README.md)

## 🎯 Metrics

| Task | Script | Metrics |
|---|---|---|
| OV emotion recognition | `score_ov.py` | $F^{EW}$ and $F^{VAD}$ |
| Single-video / video-pair perception | `score_performance.py` | Accuracy |
| VAD assessment | `score_performance.py` | SRCC and PLCC |

**$F^{EW}$** averages set F1 across five emotion-wheel mappings. **$F^{VAD}$** measures emotion-set similarity in VAD space with redundancy reduction and a cardinality factor. The lexicon, aliases, and wheel mappings are bundled under `resources/`.

## 🚀 Run Evaluation

Run from the **repository root** and replace `/path/to/...`. For expressed emotions, replace `evoked` with `expressed` in the filenames.

```bash
# OV recognition: mean scores and per-sample calculation details
python evaluation_code/score_ov.py \
  /path/to/outputs/evoked_emotion_summary.json \
  --gt /path/to/dataset/evoked_information.json \
  --output /path/to/outputs/evoked_emotion_summary.scored.json

# Single-video perception
python evaluation_code/score_performance.py \
  /path/to/outputs/evoked_single_qa.json --mode single_qa \
  --gt /path/to/dataset/evoked_QA.json \
  --output /path/to/outputs/evoked_single_qa.scored.json

# Video-pair perception
python evaluation_code/score_performance.py \
  /path/to/outputs/evoked_pair_qa.json --mode pair_qa \
  --gt /path/to/dataset/evoked_pair_QA.json \
  --output /path/to/outputs/evoked_pair_qa.scored.json

# VAD assessment
python evaluation_code/score_performance.py \
  /path/to/outputs/evoked_vad.json --mode vad \
  --gt /path/to/dataset/evoked_information.json \
  --output /path/to/outputs/evoked_vad.scored.json
```

Omit `--output` to update the input result JSON in place. Use the matching annotations for each prediction file. OV results receive $F^{EW}$, $F^{VAD}$, per-sample `ov_evaluation` details, and an aggregate summary; scores use a 0–1 scale. Use `--model-name` to select a model when needed, or `--help` for all options.

## 📝 Reporting Notes

- **OV:** the default mean includes all supplied predictions, with empty or failed predictions scored as zero. For a valid-output-only report, follow the [aggregation example](../docs/EVALUATION.md#valid-output-only-aggregation); retain nonempty out-of-lexicon and zero-score predictions.
- **QA:** incorrect and failed responses remain in the accuracy denominator.
- **VAD:** correlations use available prediction/target pairs and report their count.
- Compare models using the same sample scope and averaging convention. `gt_ov_emotions` and `final_VAD` are the recognition and VAD targets, respectively.

See [metric summaries and reporting conventions](../docs/EVALUATION.md) for valid-output aggregation and difficulty-subset reporting.

