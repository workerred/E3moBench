# -*- coding: utf-8 -*-
"""Validate metadata and map preliminary standardized VAD into bootstrap score priors."""

import json
import math
from pathlib import Path

from config import Config


class VADScoreMapper:
    """Build fixed Anchor states and ordinary candidate initialization without target leakage."""

    @staticmethod
    def load_records(path):
        """Load a list or items wrapper and reject missing/duplicate/non-basename video names."""
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            data = data.get("items")
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ValueError(f"Expected a record list or an items wrapper: {path}")
        names = [str(x.get("sample_video_name") or x.get("video") or "").strip() for x in data]
        if any(not name or Path(name).name != name or "/" in name or "\\" in name for name in names):
            raise ValueError("sample_video_name must contain only a video basename")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate video names within {path}")
        return data

    @staticmethod
    def is_anchor(record):
        return record.get("anchor_type") == "golden_anchor" or bool(record.get("golden_vad"))

    @staticmethod
    def compute_percentile_bounds(z_scores):
        """Compute robust pool-specific lower/upper order-statistic bounds.
        
        Uses integer indices at the configured 5th/95th percentiles, independently
        for each perspective and VAD dimension. Flat inputs are expanded by 0.5
        on either side so subsequent linear scaling has a nonzero denominator."""
        if not z_scores:
            return -2.0, 2.0

        sorted_scores = sorted(z_scores)
        n = len(sorted_scores)

        p5_idx = max(0, min(n - 1, int(n * Config.VAD_PERCENTILE_LOW / 100.0)))
        p95_idx = max(0, min(n - 1, int(n * Config.VAD_PERCENTILE_HIGH / 100.0)))

        P5 = sorted_scores[p5_idx]
        P95 = sorted_scores[p95_idx]

        if abs(P95 - P5) < 1e-8:
            P5 -= 0.5
            P95 += 0.5

        return P5, P95

    @staticmethod
    def map_zscore_to_mu(z_score, P5, P95):
        """Linearly map preliminary z-score between percentile bounds into [2,8].
        
        Values beyond the bounds are clipped. This is only a bootstrap prior center;
        continuous scores learned later may span the full [1,9] annotation scale."""
        if abs(P95 - P5) < 1e-8:
            return Config.TRUESKILL_MU

        mu_raw = Config.VAD_SCORE_MIN + (z_score - P5) * Config.VAD_MU_SPAN / (P95 - P5)
        return max(Config.VAD_SCORE_MIN, min(Config.VAD_SCORE_MAX, mu_raw))

    @staticmethod
    def build_golden_anchor_items(json_path, pool_type):
        """Create three fixed-dimension states per human Anchor.
        
        Recognizes current anchor_type=golden_anchor + final_VAD and legacy
        golden_vad. All three human scores must be finite and within [1,9].
        The near-zero Anchor sigma is for online calibration; no candidate labels
        are allowed to become fixed references merely because final_VAD is present."""
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"Golden-anchor JSON not found: {path}")

        data = VADScoreMapper.load_records(path)
        if not isinstance(data, list):
            raise ValueError(f"Golden-anchor JSON must be a list: {path}")

        golden_items = []
        golden_scores_by_dim = {"valence": {}, "arousal": {}, "dominance": {}}

        for record in data:
            video = str(record.get("sample_video_name", record.get("video", ""))).strip()
            if not video:
                continue

            if not VADScoreMapper.is_anchor(record):
                continue
            golden_vad = record.get("golden_vad") or record.get("final_VAD", {})

            for dim in Config.DIMENSIONS:
                score = golden_vad.get(dim)
                if score is None:
                    raise ValueError(f"Anchor {video} is missing {dim}")
                if not math.isfinite(float(score)) or not 1 <= float(score) <= 9:
                    raise ValueError(f"Invalid anchor VAD score for {video}/{dim}")

                golden_items.append(
                    {
                        "video_filename": video,
                        "pool_type": pool_type,
                        "dimension": dim,
                        "is_golden": True,
                        "golden_score": float(score),
                        "reference_score": float(score),
                        "prior_mu": float(score),
                        "mu": float(score),
                        "sigma": Config.BURN_IN_GOLDEN_SIGMA,
                        "comparison_count": 0,
                    }
                )
                golden_scores_by_dim[dim][video] = float(score)

        return golden_items, golden_scores_by_dim

    @classmethod
    def build_annotation_items(cls, json_path, pool_type, dimension, percentile_bounds):
        """Initialize non-Anchor candidates from reference_vad.normalized_VAD only.
        
        A missing preliminary value gives mu=5; every candidate starts with sigma
        1.333. Existing candidate final_VAD is intentionally ignored to avoid
        using the final evaluation target as its own initialization."""
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"Annotation JSON not found: {path}")

        data = cls.load_records(path)
        if not isinstance(data, list):
            raise ValueError(f"Annotation JSON must be a list: {path}")

        P5, P95 = percentile_bounds.get(dimension, (-2.0, 2.0))
        annotation_items = []

        for record in data:
            if cls.is_anchor(record):
                continue
            video = str(record.get("sample_video_name", record.get("video", ""))).strip()
            if not video:
                continue

            ref_vad = record.get("reference_vad", {})
            norm_vad = ref_vad.get("normalized_VAD", {}) if ref_vad else {}
            z_score = norm_vad.get(dimension)

            if z_score is not None and not math.isfinite(float(z_score)):
                raise ValueError(f"Non-finite reference VAD for {video}/{dimension}")

            if z_score is None:
                prior_mu = Config.TRUESKILL_MU
            else:
                prior_mu = cls.map_zscore_to_mu(float(z_score), P5, P95)

            annotation_items.append(
                {
                    "video_filename": video,
                    "pool_type": pool_type,
                    "dimension": dimension,
                    "is_golden": False,
                    "golden_score": None,
                    "reference_score": float(z_score) if z_score is not None else None,
                    "prior_mu": prior_mu,
                    "mu": prior_mu,
                    "sigma": Config.TRUESKILL_SIGMA,
                    "comparison_count": 0,
                }
            )

        return annotation_items

    @classmethod
    def collect_z_scores_for_pool(cls, json_path, dimension):
        """Collect finite preliminary values for one candidate-only percentile mapping."""
        path = Path(json_path)
        if not path.exists():
            return []

        data = cls.load_records(path)
        if not isinstance(data, list):
            return []

        z_scores = []
        for record in data:
            if cls.is_anchor(record):
                continue
            ref_vad = record.get("reference_vad", {})
            norm_vad = ref_vad.get("normalized_VAD", {}) if ref_vad else {}
            z_score = norm_vad.get(dimension)
            if z_score is not None:
                if not math.isfinite(float(z_score)):
                    raise ValueError(f"Non-finite reference VAD in {path}")
                z_scores.append(float(z_score))

        return z_scores
