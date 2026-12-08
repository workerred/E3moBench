# -*- coding: utf-8 -*-
"""Runtime configuration for the human VAD annotation system."""

import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")


class Config:
    """Centralized runtime configuration used by the web app, routing logic, and MLE jobs."""

    # All real paths/credentials come from a private .env. Defaults below are
    # placeholders and no local account or database identity belongs in source.
    BASE_DIR = Path(__file__).resolve().parent
    VIDEOS_DIR = Path(os.environ.get("VIDEOS_DIR", "/your/data/videos"))
    DATA_DIR = Path(os.environ.get("DATA_DIR", "/your/data"))
    EXPORTS_DIR = Path(os.environ.get("EXPORTS_DIR", "/your/output/exports"))

    # Private Flask cookie-signing secret; use a stable value across web workers.
    SECRET_KEY = os.environ.get("SECRET_KEY")
    if not SECRET_KEY:
        import secrets, warnings
        warnings.warn("SECRET_KEY is not set. A temporary random secret will be used.")
        SECRET_KEY = secrets.token_hex(32)

    SESSION_TIMEOUT = timedelta(hours=4)
    DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
    APP_HOST = os.environ.get("APP_HOST", "0.0.0.0").strip() or "0.0.0.0"
    APP_PORT = int(os.environ.get("APP_PORT", "5000"))
    FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "0").strip() == "1"

    DB_MIN_POOL_SIZE = int(os.environ.get("DB_MIN_POOL_SIZE", "1"))
    DB_MAX_POOL_SIZE = int(os.environ.get("DB_MAX_POOL_SIZE", "20"))
    DB_POOL_TIMEOUT_SECONDS = int(os.environ.get("DB_POOL_TIMEOUT_SECONDS", "30"))

    # Online provisional state (1-9 score scale). Used only for pair scheduling.
    TRUESKILL_MU = 5.0
    TRUESKILL_SIGMA = 1.333
    # Per-sample observation noise in TrueSkill, not an offline Fisher scale.
    TRUESKILL_BETA = 0.8
    # Supplemental dynamic-noise factor retained from the annotation setup.
    TRUESKILL_TAU = 0.0133
    # Prior draw probability used by TrueSkill to determine its similar margin.
    TRUESKILL_DRAW_PROBABILITY = 0.15

    # Bootstrap mapping: 5th/95th percentiles -> [2,8]; span=8-2.
    # The learned MAP scores can subsequently use the full [1,9] scale.
    VAD_MU_SPAN = 6.0
    VAD_SCORE_MIN = 2.0
    VAD_SCORE_MAX = 8.0
    VAD_PERCENTILE_LOW = 5
    VAD_PERCENTILE_HIGH = 95

    # Practice counts are per annotator and perspective-dimension subtask.
    # Practice responses provide feedback but do not enter the MAP likelihood.
    BURN_IN_MIN_TASKS = int(os.environ.get("BURN_IN_MIN_TASKS", "5"))
    # Clear Anchor-score gaps are preferred for practice. Lower gap fallbacks
    # below apply only to practice; they do not relax Bridge minimum gap=3.
    BURN_IN_SCORE_GAP_THRESHOLD = float(os.environ.get("BURN_IN_SCORE_GAP_THRESHOLD", "3.0"))
    BURN_IN_SCORE_GAP_FALLBACK_1 = float(os.environ.get("BURN_IN_SCORE_GAP_FALLBACK_1", "2.5"))
    BURN_IN_SCORE_GAP_FALLBACK_2 = float(os.environ.get("BURN_IN_SCORE_GAP_FALLBACK_2", "2.0"))
    # Fixed human Anchors retain this near-zero uncertainty during scheduling.
    BURN_IN_GOLDEN_SIGMA = float(os.environ.get("BURN_IN_GOLDEN_SIGMA", "0.0001"))


    # Legacy heuristic budget/cost settings. These targets and opponent-count
    # controls do NOT govern the current global annotation stopping condition.
    SIGMA_REDUCTION_RATE = 0.10
    ESTIMATION_BUFFER = 1.2
    SIGMA_BUDGET_TARGET = float(os.environ.get("SIGMA_BUDGET_TARGET", "0.65"))
    SIGMA_FULL_TARGET = float(os.environ.get("SIGMA_FULL_TARGET", "0.40"))
    MIN_UNIQUE_OPPONENTS_BUDGET = int(os.environ.get("MIN_UNIQUE_OPPONENTS_BUDGET", "3"))
    MIN_UNIQUE_OPPONENTS_FULL = int(os.environ.get("MIN_UNIQUE_OPPONENTS_FULL", "6"))
    TAIL_STALL_ROI_THRESHOLD = float(os.environ.get("TAIL_STALL_ROI_THRESHOLD", "0.0015"))
    BUDGET_BUFFER = float(os.environ.get("BUDGET_BUFFER", "1.10"))
    FULL_BUFFER = float(os.environ.get("FULL_BUFFER", "1.25"))
    # Search-cost bounds: uncertain primaries, close opponents, proximal Anchors.
    ROUTE_TOPK_SIGMA = int(os.environ.get("ROUTE_TOPK_SIGMA", "40"))
    ROUTE_NEIGHBOR_TOPK = int(os.environ.get("ROUTE_NEIGHBOR_TOPK", "12"))
    ANCHOR_MATCH_TOPK = int(os.environ.get("ANCHOR_MATCH_TOPK", "8"))
    ORPHAN_TOPK = int(os.environ.get("ORPHAN_TOPK", "30"))
    # Accept abs(mu_a-mu_b) >= 3, with no fixed bands or upper gap limit.
    BRIDGE_MIN_MU_GAP = float(os.environ.get("BRIDGE_MIN_MU_GAP", "3.0"))


    MIN_COMPARISONS_PER_ITEM = int(os.environ.get("MIN_COMPARISONS_PER_ITEM", "4"))

    # Actual global stop: mean OFFLINE sigma of ALL non-Anchor candidates
    # in a subtask must be strictly below this value (Anchors excluded).
    FISHER_SIGMA_THRESHOLD = float(os.environ.get("FISHER_SIGMA_THRESHOLD", "0.4"))
    # Score-change and ROI thresholds are diagnostics, not stopping rules.
    GLOBAL_DELTA_MU_THRESHOLD = float(os.environ.get("GLOBAL_DELTA_MU_THRESHOLD", "0.05"))
    ROI_WARNING_THRESHOLD = float(os.environ.get("ROI_WARNING_THRESHOLD", "0.001"))
    NIGHTLY_MLE_HOUR = int(os.environ.get("NIGHTLY_MLE_HOUR", "3"))
    NIGHTLY_MLE_TZ = os.environ.get("NIGHTLY_MLE_TZ", "Asia/Shanghai")
    # Enable in a single process only; otherwise schedule the CLI separately.
    ENABLE_NIGHTLY_SCHEDULER = os.environ.get("ENABLE_NIGHTLY_SCHEDULER", "0") == "1"
    # Per-subtask valid observations since the last snapshot; supplemental trigger.
    MIN_NEW_COMPARISONS = int(os.environ.get("MIN_NEW_COMPARISONS", "50"))
    # Eq. (7): lambda_i=lambda_0/(1+gamma*N_i); more comparisons weaken
    # the pull toward the fixed bootstrap score. Anchor scores stay hard-fixed.
    PRIOR_L2 = float(os.environ.get("PRIOR_L2", "1.0"))
    PRIOR_DECAY = float(os.environ.get("PRIOR_DECAY", "0.01"))
    # Retained optional weak-prior coefficients, separate from ordinary fitting.
    # Effective values and run mode are written into each offline snapshot.
    FINAL_PRIOR_L2 = float(os.environ.get("FINAL_PRIOR_L2", "0.15"))
    FINAL_PRIOR_DECAY = float(os.environ.get("FINAL_PRIOR_DECAY", "0.20"))
    # Eq. (9): rho*raw_Fisher_sigma+(1-rho)*previous_OFFLINE_sigma.
    # rho=0.7 is a supplemental default; record the effective value for each run.
    UNCERTAINTY_SMOOTHING = float(os.environ.get("UNCERTAINTY_SMOOTHING", "0.7"))
    # Candidate lower sigma bound; fixed near-zero Anchor uncertainties are exempt.
    UNCERTAINTY_FLOOR = 0.2
    # Private management credential; participants should use pseudonymous study IDs.
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
    EVOKED_INFO_JSON_PATH = os.environ.get("EVOKED_INFO_JSON_PATH", "").strip()
    EXPRESSED_INFO_JSON_PATH = os.environ.get("EXPRESSED_INFO_JSON_PATH", "").strip()

    # Repetition/workload guards: exhausting a cap means blocked, not converged.
    MAX_COMPARISONS_PER_PAIR = 20
    MAX_TOTAL_COMPARISONS = 300
    # Pending-task lease: release locks when a browser stops submitting.
    TASK_LOCK_SECONDS = int(os.environ.get("TASK_LOCK_SECONDS", "180"))
    PAIR_CANDIDATE_LIMIT = int(os.environ.get("PAIR_CANDIDATE_LIMIT", "100"))
    TASK_ALLOCATION_MAX_RETRIES = int(os.environ.get("TASK_ALLOCATION_MAX_RETRIES", "8"))

    DIMENSIONS = ["valence", "arousal", "dominance"]
    DIMENSION_LABELS = {"valence": "Valence", "arousal": "Arousal", "dominance": "Dominance"}

    POOL_TYPES = ["evoked", "expressed"]
    POOL_TYPE_LABELS = {"evoked": "Evoked", "expressed": "Expressed"}

    EMOTION_TRACKS = ["elicitation", "expression"]
    EMOTION_TRACK_LABELS = {"elicitation": "Evoked", "expression": "Expressed"}
    EMOTION_TRACK_PREFIXES = {"elicitation": "evoked/", "expression": "expressed/"}

    # Legacy split-file fallback. The names 200/1500 do not constrain sample counts.
    EVOKED_200_INFO_JSON_PATH = os.environ.get("EVOKED_200_INFO_JSON_PATH", "/your/data/evoked_golden_anchor_info.json").strip()
    EXPRESSED_200_INFO_JSON_PATH = os.environ.get("EXPRESSED_200_INFO_JSON_PATH", "/your/data/expressed_golden_anchor_info.json").strip()
    EVOKED_1500_INFO_JSON_PATH = os.environ.get("EVOKED_1500_INFO_JSON_PATH", "/your/data/video_info_evoked.json").strip()
    EXPRESSED_1500_INFO_JSON_PATH = os.environ.get("EXPRESSED_1500_INFO_JSON_PATH", "/your/data/video_info_expressed.json").strip()


    # Optional OSS credentials remain empty in source. Local playback needs no OSS.
    OSS_ENDPOINT = os.environ.get("OSS_ENDPOINT", "").strip()
    OSS_BUCKET = os.environ.get("OSS_BUCKET", "").strip()
    OSS_ACCESS_KEY_ID = os.environ.get("OSS_ACCESS_KEY_ID", "").strip()
    OSS_ACCESS_KEY_SECRET = os.environ.get("OSS_ACCESS_KEY_SECRET", "").strip()
    OSS_BUCKET_PUBLIC_BASE_URL = os.environ.get("OSS_BUCKET_PUBLIC_BASE_URL", "").strip()
    OSS_SIGNED_URL_EXPIRE_SECONDS = int(os.environ.get("OSS_SIGNED_URL_EXPIRE_SECONDS", "900"))
    OSS_USE_SIGNED_URLS = os.environ.get("OSS_USE_SIGNED_URLS", "0").strip() == "1"

    CSV_HEADERS = ["video_filename", "mu_score", "sigma", "comparison_count", "is_converged"]

    @classmethod
    def validate_dimension(cls, dimension):
        return dimension in cls.DIMENSIONS

    @classmethod
    def validate_pool_type(cls, pool_type):
        return pool_type in cls.POOL_TYPES

    @classmethod
    def validate_emotion_track(cls, emotion_track):
        return emotion_track in cls.EMOTION_TRACKS

    @classmethod
    def get_info_json_paths(cls, pool_type):
        if pool_type == "evoked":
            return cls.EVOKED_200_INFO_JSON_PATH, cls.EVOKED_1500_INFO_JSON_PATH
        if pool_type == "expressed":
            return cls.EXPRESSED_200_INFO_JSON_PATH, cls.EXPRESSED_1500_INFO_JSON_PATH
        raise ValueError(f"Unsupported pool_type: {pool_type}")

    @classmethod
    def get_track_prefix(cls, emotion_track):
        if not cls.validate_emotion_track(emotion_track):
            raise ValueError(f"Unsupported emotion track: {emotion_track}")
        return cls.EMOTION_TRACK_PREFIXES[emotion_track]

    @classmethod
    def get_oss_public_base_url(cls):
        if cls.OSS_BUCKET_PUBLIC_BASE_URL:
            return cls.OSS_BUCKET_PUBLIC_BASE_URL.rstrip("/")
        if cls.OSS_BUCKET and cls.OSS_ENDPOINT:
            endpoint = cls.OSS_ENDPOINT.removeprefix("https://").removeprefix("http://")
            return f"https://{cls.OSS_BUCKET}.{endpoint}"
        return ""

    @classmethod
    def ensure_runtime_dirs(cls):
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
