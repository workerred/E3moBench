<div align="center">
 <div>
<a href="https://github.com/workerred/E3moBench"><img src="https://img.shields.io/github/stars/workerred/E3moBench"/></a>
    <a href="https://arxiv.org/abs/2608.10796"><img src="https://img.shields.io/badge/Arxiv-2608.10796-yellow"/></a>
    <a href="https://huggingface.co/datasets/Workerred/E3mo-Bench"><img src="https://img.shields.io/badge/Data-E3moBench-green"></a>

</div>

<!-- Optional logo: place assets/logo.png here, then uncomment the next line. -->
<!-- <img src="assets/logo.png" alt="E3mo-Bench logo" width="150"> -->

<h1>E<sup>3</sup>mo-Bench: A Scalable Benchmark for Multimodal Evoked and Expressed Emotion Understanding via Bayesian Pairwise Alignment</h1>

**One Benchmark, Two Perspectives: What Videos Express and What They Evoke.**


<div align="center">
<div>
    <a href="https://scholar.google.com.hk/citations?hl=zh-CN&user=6KCeFTQAAAAJ&view_op=list_works&gmla=AH8HC4zpp4nUK5A3YmkhcwdHF2O5NwoCsCInYb0SW2ZHWxl-tUMaE_8OISiYvwIAfFSyg033cF7FLxHchO-sedO9qI_fHD0QlzjsiUCAvSc" target="_blank">Lancheng Gao</a><sup>1</sup>,
    <a href="https://scholar.google.com/citations?user=JYqad5sAAAAJ&hl=zh-CN" target="_blank">Ziheng Jia</a><sup>1</sup>,
    <a href="https://orcid.org/0009-0005-3101-8865" target="_blank">Shengyan Li</a><sup>1</sup>,
   
</div>

<div>
      <a href="https://www.linkedin.com/in/%E5%AD%90%E8%BD%A9-%E9%82%A2-8a00743a6/" target="_blank">Zixuan Xing</a><sup>1</sup>,
      <a href="https://scholar.google.com.hk/citations?hl=zh-CN&user=lGt-KkwAAAAJ" target="_blank">Jiarui Wang</a><sup>1</sup>,
    <a href="https://scholar.google.com/citations?user=r0bRaCMAAAAJ&hl=en" target="_blank">Huiyu Duan</a><sup>1</sup>,
    <a href="https://minxiongkuo.github.io/" target="_blank">Xiongkuo Min</a><sup>1</sup><sup>#</sup>
</div>
  <div>
        <sup>1</sup>Shanghai Jiao Tong University
    </div>   
<div>
    <sup># </sup>Corresponding author 
</div>



[**Paper**](https://arxiv.org/abs/2608.10796) · [**Dataset**](#dataset) · [**Inference**](#inference) · [**Evaluation**](#evaluation) · [**BPA & VAD Annotation**](#bpa) · [**Citation**](#citation)

</div>

<!-- Project overview figure. See assets/README.md for image filenames. -->
<p align="center">
  <img src="assets/Teaser.png" alt="E3mo-Bench overview: examples, benchmark results, and E3mo-Score" width="100%">
</p>

<div align="left">
<a id="overview"></a>

## 🌟 Overview

**E<sup>3</sup>mo-Bench** evaluates two complementary affective perspectives in audio-visual videos: **evoked emotion**, the affective response elicited in the viewer, and **expressed emotion**, the emotion conveyed by subjects in the clip. Each video has one predefined primary perspective.

The benchmark contains **2,176 videos** and **10,122 question-answer pairs**, covering **Perception**, **Open-Vocabulary Recognition**, and **VAD Assessment**. It combines a **383-sample Golden Anchor Set** with a **1,793-sample Broad-Coverage Set** stratified into Easy, Medium, and Hard subsets.

The paper introduces **Bayesian Pairwise Alignment (BPA)** to recover anchor-referenced VAD scores from sparse comparisons, and **E<sup>3</sup>mo-Score**, a training-free committee-based agent for VAD estimation.

**The code release includes reference inference and evaluation, along with the core BPA logic shared by human VAD annotation and E<sup>3</sup>mo-Score.** We provide a human VAD annotation system as a concrete implementation example of this shared framework.

<a id="release"></a>

## 📢 Release

<!-- Dates below indicate README announcement dates; update them to match the public release timeline. -->

- [2026/12/8] 🔥 We release the [human VAD annotation code](vad_annotation_code/README.md), demonstrating the core **BPA** logic underlying both human annotation and **E<sup>3</sup>mo-Score**.
- [2026/12/7] 🤗 We release the [E<sup>3</sup>mo-Bench dataset](https://huggingface.co/datasets/Workerred/E3mo-Bench) on Huggingface.
- [2026/12/6] 🔥 We release the [reference inference code](inference_code/README.md) for both evoked and expressed emotion understanding across all benchmark tasks.
- [2026/12/3] 🔥 We release the [reference inference code](inference_code/README.md) for both evoked and expressed emotion understanding across all benchmark tasks.
- [2026/12/2] 🔥 We release the [evaluation code](evaluation_code/README.md) for perception accuracy, OV recognition, and VAD assessment, together with the frozen emotion lexicon, alias dictionary, and five emotion-wheel mappings.
- [2026/12/1] 🎉 Our work ["E<sup>3</sup>mo-Bench: A Scalable Benchmark for Multimodal Evoked and Expressed Emotion Understanding via Bayesian Pairwise Alignment"](https://arxiv.org/abs/2608.10796) has been accepted by **AAAI 2027**!



<a id="dataset"></a>

## 📚 Dataset


<p align="center">
  <img src="assets/benchmark_construction.png" alt="E3mo-Bench dataset construction and annotation pipeline" width="100%">
</p>

The E<sup>3</sup>mo-Bench dataset is available at [https://huggingface.co/datasets/Workerred/E3mo-Bench](https://huggingface.co/datasets/Workerred/E3mo-Bench). See [dataset layout and field definitions](docs/DATASET.md) for the six annotation files, video naming, difficulty splits, and human-anchor targets.

<a id="tasks"></a>

## 🎯 Tasks

| Task | Setting | Output | Evaluation |
|---|---|---|---|
| Perception | Single video and video pair | Yes-or-No / What-How option letters | Accuracy |
| Recognition | Single video | Dominant emotion, OV emotion set, and reasoning | $F^{\mathrm{EW}}$, $F^{\mathrm{VAD}}$ |
| Assessment | Single video | Valence, arousal, and dominance scores | SRCC and PLCC |

Perception questions cover emotion, valence, arousal, and dominance. Recognition and assessment are conditioned on the video's assigned affective perspective.



<a id="quick-start"></a>

## 🚀 Quick Start

1. Download the dataset from [Hugging Face](https://huggingface.co/datasets/Workerred/E3mo-Bench); see the [data layout and field definitions](docs/DATASET.md).
2. Follow the [inference guide](inference_code/README.md) to install the environment, validate inputs, and run either all tasks or an individual task.
3. Follow the [evaluation guide](evaluation_code/README.md) to score OV predictions, perception answers, and VAD estimates.
4. Explore the shared BPA framework through the [human VAD annotation example](vad_annotation_code/README.md).

All example paths are placeholders. Replace them with your dataset, checkpoint, and output locations.

<a id="bpa"></a>

## 🧠 BPA & VAD Annotation

**BPA** is the shared framework behind **human VAD annotation** and **E<sup>3</sup>mo-Score**. It converts pairwise judgments into anchor-referenced continuous VAD scores through adaptive pair scheduling, reliability-aware Bayesian optimization, and uncertainty estimation.

<p align="center">
  <img src="assets/e3mo_score.png" alt="E3mo-Score framework built on Bayesian Pairwise Alignment" width="100%">
</p>

We open-source the **core BPA logic**, using [human VAD annotation](vad_annotation_code/README.md) as an implementation example. The example includes a web interface for comparing two videos, exploration/Anchor/Bridge scheduling, fixed human Anchors, and joint estimation of VAD scores, annotator reliability, and the tie margin. E<sup>3</sup>mo-Score applies the same BPA framework to judgments produced by an MLLM committee.

After completing the [setup and data configuration](vad_annotation_code/README.md), start the annotation website:

```bash
cd vad_annotation_code
python app.py
```

After collecting comparisons for the VAD subtasks, run the following in another terminal from the repository root:

```bash
cd vad_annotation_code
python tools/run_nightly_mle.py --force
python tools/export_dimension_scores_with_base_info.py
python tools/build_pair2score_vad_exports.py
```

See [vad_annotation_code/README.md](vad_annotation_code/README.md) for configuration, website usage, and export details.

<a id="inference"></a>

## 🔍 Inference

The reference implementation uses **Qwen2.5-Omni** as an example and covers both affective perspectives, single-video and video-pair perception, OV recognition, and VAD assessment.

See [inference_code/README.md](inference_code/README.md) for installation, input validation, full-benchmark runs, individual task commands, and output formats.

<a id="evaluation"></a>

## 📊 Evaluation

Evaluate **perception accuracy**, **OV recognition ($F^{\mathrm{EW}}$ and $F^{\mathrm{VAD}}$)**, and **VAD correlations (SRCC/PLCC)** without loading model weights. Frozen lexicon, alias, and emotion-wheel resources are included.

See [evaluation_code/README.md](evaluation_code/README.md) for commands and metric details, and [reporting conventions](docs/EVALUATION.md) for averaging and subset definitions.

<a id="benchmark-results"></a>

<!-- ## 📈 Benchmark Results

<p align="center">
  <img src="assets/performance_overview.png" alt="Benchmark comparison for evoked and expressed emotion understanding" width="100%">
</p>

See the [paper](https://arxiv.org/abs/2608.10796) for more details of benchmark experiments and E<sup>3</sup>mo-Score results. When comparing against a published table, match its dataset revision, model coverage, and OV averaging convention. -->


<a id="citation"></a>

## 📖 Citation

If this benchmark or code is useful to your research, please cite:

```bibtex
@article{gao2026e3mobench,
  title={E$^3$mo-Bench: A Scalable Benchmark for Multimodal Evoked and Expressed Emotion Understanding via Bayesian Pairwise Alignment},
  author={Gao, Lancheng and Jia, Ziheng and Li, Shengyan and Xing, Zixuan and Wang, Jiarui and Duan, Huiyu and Min, Xiongkuo},
  journal={arXiv preprint arXiv:2608.10796},
  year={2026},
  url={https://arxiv.org/abs/2608.10796}
}
```


<a id="contact"></a>

## 📬 Contact

Please contact the first author of this paper for queries.

- Lancheng Gao, `gaolancheng@sjtu.edu.cn`, @workerred
