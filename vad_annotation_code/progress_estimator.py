# Optional heuristic cost estimates; these do not determine annotation completion.
# -*- coding: utf-8 -*-
"""Legacy heuristic annotation-cost estimator retained for compatibility only.

The current management endpoint reports measured offline statistics instead.
Budget/full predictions in this module never govern the BPA stopping rule."""

import json
import logging
import math

from config import Config

logger = logging.getLogger(__name__)


class ProgressEstimator:
    """Estimate optional collection cost from historical sigma reduction; not a convergence test."""

    EMPIRICAL_WEIGHT = 0.7
    THEORETICAL_RATE = Config.SIGMA_REDUCTION_RATE
    CONSERVATIVE_FACTOR = 0.6

    def _load_snapshot_history(self, conn, pool_type, dimension):
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT snapshot_data, metadata, created_at
                    FROM mle_snapshots
                    WHERE pool_type = %s AND dimension = %s
                    ORDER BY created_at ASC
                    """,
                    (pool_type, dimension),
                )
                rows = cur.fetchall()
                if not rows:
                    return []

                snapshots = []
                for row in rows:
                    snapshot_data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
                    metadata = row[1] if isinstance(row[1], dict) else json.loads(row[1])
                    snapshots.append(
                        {
                            "sample_ids": snapshot_data.get("sample_ids", []),
                            "sigma_values": snapshot_data.get("sigma_values", []),
                            "day_comparison_count": metadata.get("day_comparison_count", 0),
                            "created_at": row[2],
                        }
                    )
                return snapshots
        except Exception as exc:
            logger.debug("Failed to load MLE snapshot history: %s", exc)
            return []

    def _compute_empirical_rate(self, snapshots):
        if len(snapshots) < 2:
            return None

        rates = []
        for index in range(1, min(len(snapshots), 4)):
            prev = snapshots[index - 1]
            curr = snapshots[index]
            prev_sigmas = prev.get("sigma_values", [])
            curr_sigmas = curr.get("sigma_values", [])
            day_comp = curr.get("day_comparison_count", 0)
            if not prev_sigmas or not curr_sigmas or day_comp <= 0:
                continue

            prev_ids = prev.get("sample_ids", [])
            curr_ids = curr.get("sample_ids", [])
            if prev_ids and curr_ids:
                prev_map = dict(zip(prev_ids, prev_sigmas))
                curr_map = dict(zip(curr_ids, curr_sigmas))
                common_ids = [sample_id for sample_id in prev_map.keys() if sample_id in curr_map]
                if not common_ids:
                    continue
                sigma_pairs = [(prev_map[sample_id], curr_map[sample_id]) for sample_id in common_ids]
            else:
                if len(prev_sigmas) != len(curr_sigmas):
                    continue
                sigma_pairs = list(zip(prev_sigmas, curr_sigmas))

            video_rates = []
            for prev_sigma, curr_sigma in sigma_pairs:
                if prev_sigma <= 0 or curr_sigma <= 0:
                    continue
                ratio = curr_sigma / prev_sigma
                if ratio >= 1.0:
                    continue
                rate = 1.0 - ratio ** (1.0 / day_comp)
                video_rates.append(rate)

            if video_rates:
                rates.append(sum(video_rates) / len(video_rates))

        if not rates:
            return None
        return sum(rates) / len(rates)

    def _blend_reduction_rate(self, empirical_rate, comparison_count):
        if empirical_rate is None or comparison_count < 20:
            return Config.SIGMA_REDUCTION_RATE, False
        blended = self.EMPIRICAL_WEIGHT * empirical_rate + (1.0 - self.EMPIRICAL_WEIGHT) * self.THEORETICAL_RATE
        # ?? nightly ??????????????????
        blended = max(blended, self.THEORETICAL_RATE * 0.60)
        blended = max(0.01, min(0.30, blended))
        return blended, True

    def _get_daily_eta(self, conn, pool_type, dimension):
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT metadata
                    FROM mle_snapshots
                    WHERE pool_type = %s AND dimension = %s
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (pool_type, dimension),
                )
                row = cur.fetchone()
                if not row:
                    return None
                metadata = row[0] if isinstance(row[0], dict) else json.loads(row[0])
                reliability = metadata.get("annotator_reliability", {})
                if not reliability:
                    return None
                values = [float(value) for value in reliability.values()]
                return sum(values) / len(values)
        except Exception as exc:
            logger.debug("Failed to read daily eta: %s", exc)
            return None

    def _estimate_remaining_for_target(self, ratings_dict, target_sigma, reduction_rate, buffer_factor):
        remaining_per_item = []
        for data in ratings_dict.values():
            sigma = float(data["sigma"])
            if sigma <= target_sigma:
                remaining_per_item.append(0.0)
                continue
            try:
                remaining = math.log(target_sigma / sigma) / math.log(1 - max(reduction_rate, 0.01))
            except (ValueError, ZeroDivisionError):
                remaining = max(0.0, (sigma - target_sigma) / 0.3)
            remaining_per_item.append(max(0.0, remaining))
        return int((sum(remaining_per_item) / 2.0) * buffer_factor)

    def estimate_remaining_comparisons(self, ratings_dict, comparison_count, pool_type=None, dimension=None, conn=None):
        convergence_threshold = Config.TRUESKILL_BETA / 2
        reduction_rate = Config.SIGMA_REDUCTION_RATE
        snapshot_based = False
        daily_eta = None

        if conn and pool_type and dimension:
            snapshots = self._load_snapshot_history(conn, pool_type, dimension)
            empirical_rate = self._compute_empirical_rate(snapshots)
            reduction_rate, snapshot_based = self._blend_reduction_rate(empirical_rate, comparison_count)
            daily_eta = self._get_daily_eta(conn, pool_type, dimension)

            unconverged_sigmas = [
                float(data["sigma"])
                for data in ratings_dict.values()
                if float(data["sigma"]) >= convergence_threshold
            ]
            if unconverged_sigmas:
                avg_unconverged = sum(unconverged_sigmas) / len(unconverged_sigmas)
                if avg_unconverged < 2 * Config.TRUESKILL_BETA:
                    reduction_rate *= self.CONSERVATIVE_FACTOR

        budget_remaining = self._estimate_remaining_for_target(
            ratings_dict, Config.SIGMA_BUDGET_TARGET, reduction_rate, Config.BUDGET_BUFFER
        )
        full_remaining = self._estimate_remaining_for_target(
            ratings_dict, Config.SIGMA_FULL_TARGET, reduction_rate, Config.FULL_BUFFER
        )
        budget_total_estimated = comparison_count + max(0, budget_remaining)
        full_total_estimated = comparison_count + max(0, full_remaining)
        budget_progress_percentage = (comparison_count / budget_total_estimated * 100) if budget_total_estimated > 0 else 100.0
        full_progress_percentage = (comparison_count / full_total_estimated * 100) if full_total_estimated > 0 else 100.0

        unconverged_sigmas = [
            float(data["sigma"])
            for data in ratings_dict.values()
            if float(data["sigma"]) >= convergence_threshold
        ]
        avg_sigma = (
            sum(unconverged_sigmas) / len(unconverged_sigmas)
            if unconverged_sigmas
            else self._calculate_avg_sigma(ratings_dict)
        )
        num_unconverged = len(unconverged_sigmas)

        return {
            "remaining": budget_remaining,
            "total_estimated": budget_total_estimated,
            "current_progress": comparison_count,
            "avg_sigma": avg_sigma,
            "unconverged_count": num_unconverged,
            "progress_percentage": round(budget_progress_percentage, 1),
            "is_complete": num_unconverged == 0,
            "sigma_reduction_rate": round(reduction_rate, 4),
            "snapshot_based": snapshot_based,
            "daily_eta": round(daily_eta, 4) if daily_eta is not None else None,
            "budget_remaining": budget_remaining,
            "budget_total_estimated": budget_total_estimated,
            "budget_progress_percentage": round(budget_progress_percentage, 1),
            "full_remaining": full_remaining,
            "full_total_estimated": full_total_estimated,
            "full_progress_percentage": round(full_progress_percentage, 1),
            "tail_extra_needed": max(0, full_total_estimated - budget_total_estimated),
            "stalled_risk_count": 0,
        }

    def estimate_from_batch_items(self, items, total_comparisons, pool_type=None, dimension=None, conn=None):
        if not items:
            return {
                "remaining": 0,
                "total_estimated": 0,
                "current_progress": 0,
                "avg_sigma": 0.0,
                "unconverged_count": 0,
                "progress_percentage": 100.0,
                "is_complete": True,
                "sigma_reduction_rate": Config.SIGMA_REDUCTION_RATE,
                "snapshot_based": False,
                "daily_eta": None,
                "budget_remaining": 0,
                "budget_total_estimated": 0,
                "budget_progress_percentage": 100.0,
                "full_remaining": 0,
                "full_total_estimated": 0,
                "full_progress_percentage": 100.0,
                "tail_extra_needed": 0,
                "stalled_risk_count": 0,
            }

        ratings_dict = {item.get("video_filename", str(index)): item for index, item in enumerate(items)}
        return self.estimate_remaining_comparisons(
            ratings_dict,
            total_comparisons,
            pool_type=pool_type,
            dimension=dimension,
            conn=conn,
        )

    def _calculate_avg_sigma(self, ratings_dict):
        if not ratings_dict:
            return 0.0
        sigmas = [float(data["sigma"]) for data in ratings_dict.values()]
        return sum(sigmas) / len(sigmas)

    def get_convergence_prediction(self, ratings_dict, comparison_count):
        very_close = 0
        close = 0
        moderate = 0
        far = 0
        very_far = 0

        for data in ratings_dict.values():
            sigma = float(data["sigma"])
            if sigma < 2.5:
                very_close += 1
            elif sigma < 3.5:
                close += 1
            elif sigma < 5.0:
                moderate += 1
            elif sigma < 7.0:
                far += 1
            else:
                very_far += 1

        total = len(ratings_dict)
        return {
            "converged": very_close,
            "very_close_to_convergence": close,
            "moderately_close": moderate,
            "far_from_convergence": far,
            "very_far": very_far,
            "total_videos": total,
            "convergence_rate": round((very_close / total * 100), 1) if total > 0 else 0,
        }

    def should_warn_slow_progress(self, comparison_count, ratings_dict):
        if comparison_count < 100:
            return {"should_warn": False}

        convergence_threshold = Config.TRUESKILL_BETA / 2
        unconverged = sum(
            1 for data in ratings_dict.values()
            if float(data["sigma"]) >= convergence_threshold
        )
        total = len(ratings_dict)
        unconverged_ratio = unconverged / total if total > 0 else 0

        if comparison_count >= 100 and unconverged_ratio > 0.5:
            return {
                "should_warn": True,
                "message": f"{comparison_count} comparisons completed, but {unconverged} videos ({unconverged_ratio*100:.1f}%) are still unconverged",
                "suggestion": "More comparisons may be needed, or the data quality should be checked",
            }

        if comparison_count >= Config.MAX_TOTAL_COMPARISONS:
            return {
                "should_warn": True,
                "message": f"Reached the maximum comparison limit ({Config.MAX_TOTAL_COMPARISONS})",
                "suggestion": "Consider stopping annotation or relaxing the convergence threshold",
            }

        return {"should_warn": False}
