# 📊 Evaluation and Reporting

[Project home](../README.md) · [Dataset](DATASET.md) · [Evaluation commands](../evaluation_code/README.md)

## 🎯 Tasks and Metrics

| Task | Metric | Ground truth |
|---|---|---|
| Single-video / video-pair perception | Accuracy | `qa_judge.answer`, `qa_choose.answer` |
| OV emotion recognition | $F^{EW}$, $F^{VAD}$ | `gt_ov_emotions` |
| VAD assessment | SRCC, PLCC | `final_VAD` (`valence`, `arousal`, `dominance`) |

Use `*_information.json` for emotion and VAD targets, `*_QA.json` for single-video QA, and `*_pair_QA.json` for video-pair QA. Match each prediction file to the same perspective and sample IDs.

## 📐 Metric Summary

- **Accuracy:** the fraction of questions answered correctly.
- **$F^{EW}$:** mean set F1 across five emotion-wheel mappings: Plutchik, Parrott, Shaver, Geneva, and Russell.
- **$F^{VAD}$:** soft matching between emotion sets in VAD space, with redundant terms merged and a cardinality factor applied.
- **SRCC / PLCC:** rank and linear correlations between predicted and reference VAD scores, calculated per dimension.

OV scoring uses the bundled lexicon, alias dictionary, and wheel mappings. It adds `F_EW`, `F_VAD`, and calculation details to each sample, together with mean scores in the summary. OV scores range from **0 to 1**. The wheel mappings follow prior emotion theories.

## 📝 Default Reporting

| Evaluation | Included results |
|---|---|
| OV recognition | All supplied predictions; empty or failed predictions receive zero |
| Perception QA | All evaluated questions; incorrect or failed answers count as wrong |
| VAD assessment | Available prediction/target pairs, with their counts reported |

Compare models using the same sample scope and averaging rule. Missing prediction rows are reported against supplied GT rather than automatically added.

<a id="valid-output-only-aggregation"></a>

## ✅ Valid-output-only Aggregation

For an OV report that excludes empty or failed predictions, aggregate the per-sample scores after running `score_ov.py`:

```python
import json
from pathlib import Path
from statistics import mean

rows = json.loads(
    Path("/path/to/ov_predictions.scored.json").read_text(encoding="utf-8")
)["results"]
valid = [
    row for row in rows
    if row["ov_evaluation"]["parsing"]["emotions"]
    and row["ov_evaluation"]["parsing"]["source"] != "execution_error"
]
if not valid:
    raise ValueError("No non-empty predictions to average")

print(f"Valid / supplied: {len(valid)} / {len(rows)}")
print(f"Excluded: {len(rows) - len(valid)}")
print(f"F_EW: {mean(row['F_EW'] for row in valid):.6f}")
print(f"F_VAD: {mean(row['F_VAD'] for row in valid):.6f}")
```

Retain nonempty predictions even when they are outside the lexicon or score zero. Report the valid and excluded counts; this filtering applies to OV reporting, not QA accuracy.

## 🧩 Difficulty and Anchor Subsets

Group Broad-Coverage samples by `difficulty`: `easy`, `medium`, or `hard`. Use `anchor_type == "golden_anchor"` for the separate Anchor subset.

Calculate each OV subset score over its included samples. Overall OV scores are sample means, not equally weighted means of the four subset scores. Perception difficulty tables use single-video QA; video-pair QA is reported separately.

For installation and scoring commands, see the [evaluation README](../evaluation_code/README.md).
