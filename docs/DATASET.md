# 📚 E<sup>3</sup>mo-Bench Dataset

Download the annotations and videos from [🤗 Hugging Face](https://huggingface.co/datasets/Workerred/E3mo-Bench). E<sup>3</sup>mo-Bench covers **evoked emotion** (the viewer's emotional response) and **expressed emotion** (the emotion conveyed by subjects in a video).

## 📊 Dataset Statistics

| Item | Evoked | Expressed | Total |
|---|---:|---:|---:|
| Videos | 1,057 | 1,119 | **2,176** |
| Golden Anchor samples | 190 | 193 | 383 |
| Broad-Coverage samples | 867 | 926 | 1,793 |
| Single-video perception questions | 2,110 | 2,234 | 4,344 |
| Video-pair perception questions | 1,824 | 1,778 | 3,602 |
| Open-vocabulary recognition questions | 1,057 | 1,119 | 2,176 |
| **Total QA pairs** | **4,991** | **5,131** | **10,122** |

The Broad-Coverage set contains **860 Easy**, **376 Medium**, and **557 Hard** samples. Golden Anchor targets are human-annotated and form a separate evaluation subset.

Each perception record contains two questions: one judgment question and one multiple-choice question. Every video also has valence, arousal, and dominance (VAD) targets on a **1–9 scale**; these triples are not counted as additional QA pairs.

## 🗂️ Data Files

```text
dataset/
├── evoked_information.json
├── expressed_information.json
├── evoked_QA.json
├── expressed_QA.json
├── evoked_pair_QA.json
├── expressed_pair_QA.json
├── evoked_videos/
│   ├── 0.mp4
│   └── ...
└── expressed_videos/
    ├── 0.mp4
    └── ...
```

The `*_information.json` files contain sample metadata and ground truth; `*_QA.json` and `*_pair_QA.json` contain single-video and video-pair perception questions, respectively. All six annotation files are UTF-8 JSON arrays.

Video IDs are independent within each perspective; identical numbers across folders do not identify the same video.

## 🏷️ Ground-Truth Fields

| Field | Meaning |
|---|---|
| `sample_id` | Integer sample ID within the perspective |
| `sample_video_name`, `video` | Video filename; both fields identify the same file |
| `gt_domain` | Emotion perspective: `evoked` or `expressed` |
| `transcript` | Video transcript, when available |
| `dataset` | Source dataset |
| `gt_dominant_emotion` | Dominant emotion label |
| `gt_ov_emotions` | List of open-vocabulary emotion labels used for recognition evaluation |
| `final_VAD` | Evaluation targets with keys `valence`, `arousal`, and `dominance`, each on a 1–9 scale |
| `anchor_type` | `golden_anchor` or `non_anchor` |
| `difficulty` | `easy`, `medium`, or `hard`; `null` for Golden Anchor samples |
| `causal_reasoning` | Reference explanation of the emotional cues and causes |
| `reference_vad` | Auxiliary VAD estimates and normalization information; evaluation uses `final_VAD` |
| `category` | Content category, provided for evoked samples |

Within `reference_vad`, `lexicon_based_VAD` stores lexicon-derived estimates, `normalized_VAD` stores normalized scores, and `count_adj` is the number of lexicon-matched tokens. Some expressed samples also contain `prob_based_VAD`, a probability-based estimate. Each VAD object uses `valence`, `arousal`, and `dominance`.

## ❓ QA Fields

| Field | Meaning |
|---|---|
| `_qa_type` | Question perspective: `evoked` or `expressed` |
| `qa_judge` | Yes-or-No question |
| `qa_choose` | What-How question |
| `video_a`, `video_b` | Video-pair objects, each containing `sample_id`, `video`, and `transcript` |

Single-video QA records contain `sample_id`, `sample_video_name`, `transcript`, `_qa_type`, `qa_judge`, and `qa_choose`. Video-pair records use `video_a` and `video_b` in place of the single-video fields.

Each question contains `index` (template ID), `question`, `options`, `answer`, and `perception` (`emotion`, `valence`, `arousal`, or `dominance`). Judgment answers are Boolean; multiple-choice answers are strings. Single-video options and pair choice options are letter-to-text objects; pair judgment options are ordered lists.

See the [inference guide](../inference_code/README.md) and [evaluation guide](../evaluation_code/README.md) for usage.
