# 🎬 Human VAD Pairwise Annotation

A web-based annotation system using **Bayesian Pairwise Alignment (BPA)** to collect continuous **Valence, Arousal, and Dominance** scores for **evoked** and **expressed** emotions.

- Compare two videos: **A higher / Similar / B higher**.
- Schedule comparisons through exploration, Anchor calibration, and Bridge sampling.
- Estimate VAD scores and annotator reliability, inspect progress, and export results.

## 🚀 Setup

Run commands from this folder:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
psql "postgresql://username:password@localhost:5432/e3mo_vad" -f schema.sql
```

Prepare a PostgreSQL database and replace the connection string above. In `.env`, configure `DATABASE_URL`, `SECRET_KEY`, the data/output paths, and `ADMIN_PASSWORD`.

For an existing database, apply `migrations/2026-12-08-paper-bpa.sql` and run the optimizer with `--force` before resuming annotation.

## 📁 Data

Set `EVOKED_INFO_JSON_PATH`, `EXPRESSED_INFO_JSON_PATH`, and `VIDEOS_DIR` to match:

```text
dataset/
├── evoked_information.json
├── expressed_information.json
├── evoked_videos/
└── expressed_videos/
```

Each information file contains a list of records. `sample_video_name` must match the video basename. Anchor records use `anchor_type="golden_anchor"` and human `final_VAD`; ordinary candidates are initialized from `reference_vad.normalized_VAD`. `transcript` is optional.

## 🖥️ Website

```powershell
python app.py
```

Open `http://127.0.0.1:5000`, enter an annotator ID, and select a perspective and VAD dimension. The first five comparisons per annotator/subtask are practice questions and are excluded from score fitting. Samples are imported when the session starts.

Open `/admin` to inspect scores, reliability, and graph diagnostics or download snapshots. Log in as `admin` using `ADMIN_PASSWORD`. Regular annotation pages hide scores and reliability.

## ⚙️ Optimize and export

```powershell
# Update subtasks with at least 50 new valid comparisons.
python tools/run_nightly_mle.py

# Refit all imported subtasks.
python tools/run_nightly_mle.py --force

# Export offline scores and merge the three VAD dimensions.
python tools/export_dimension_scores_with_base_info.py
python tools/build_pair2score_vad_exports.py

# Export annotator reliability.
python tools/export_annotator_dimension_confidence.py
```

Results are saved under `EXPORTS_DIR`, including dimension scores, merged `final_VAD` files, reliability statistics, and plots. Run offline optimization before exporting VAD labels.

Automatic nightly optimization is disabled by default. Use the CLI, or enable `ENABLE_NIGHTLY_SCHEDULER=1` in a single web process.

## ✅ Tests

```powershell
python -m unittest discover -s tests -v
```
