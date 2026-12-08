# Core service: orchestrates session creation, task retrieval, submission, and export responses.
"""Application service for shared annotation flows (v3, no batch concept)."""


from config import Config
from db import Database
from repositories.annotation_repo import AnnotationRepository
from services.export_service import ExportService
from services.reference_prior_service import ReferencePriorService
from services.task_allocator import TaskAllocator
from services.video_service import VideoService


class AnnotationService:
    """Coordinates validation, repositories, and response shaping (v3)."""

    def __init__(self, database=None, repository=None):
        self.database = database or Database()
        self.repository = repository or AnnotationRepository(self.database)

    @staticmethod
    def validate_start_request(req_data):
        pool_type = (req_data.get("pool_type") or "").strip().lower()
        annotator_id = (req_data.get("annotator_id") or "").strip()
        dimension = (req_data.get("dimension") or "").strip().lower()

        if not Config.validate_pool_type(pool_type):
            raise ValueError("Invalid pool type. Choose evoked or expressed.")
        if not annotator_id:
            raise ValueError("Annotator ID must not be empty.")
        if not Config.validate_dimension(dimension):
            raise ValueError("Invalid VAD dimension. Choose Valence, Arousal, or Dominance.")

        return {
            "pool_type": pool_type,
            "annotator_id": annotator_id,
            "dimension": dimension,
        }

    def start_session(self, req_data):
        if not self.database.is_configured():
            raise RuntimeError("DATABASE_URL is not configured. The shared annotation session cannot start.")

        payload = self.validate_start_request(req_data)
        pool_type = payload["pool_type"]
        dimension = payload["dimension"]

        seed_items = ReferencePriorService.build_seed_items_for_dimension(
            pool_type, dimension
        )
        if not seed_items:
            raise ValueError(
                "No videos were found. Please check whether the JSON file paths are configured correctly."
            )

        track_map = {"evoked": "elicitation", "expressed": "expression"}
        emotion_track = track_map.get(pool_type, "elicitation")
        payload["oss_prefix"] = Config.get_track_prefix(emotion_track)
        payload["emotion_track"] = emotion_track

        record = self.repository.ensure_annotator_and_seed(
            payload["annotator_id"], pool_type, dimension, seed_items
        )
        pool_progress = self.repository.get_annotator_pool_progress(record["annotator_pk"])
        return {**payload, **record, "annotator_pool_progress": pool_progress}

    def get_next_pair(self, session_state):
        task = self.repository.allocate_task(
            session_state["pool_type"],
            session_state["dimension"],
            session_state["annotator_pk"],
            TaskAllocator(),
        )

        if hasattr(self.repository, "get_dimension_run_state_for_current"):
            run_state = self.repository.get_dimension_run_state_for_current(
                session_state["pool_type"], session_state["dimension"]
            )
        else:
            run_state = {
                "budget_complete": False,
                "full_complete": False,
                "stalled_tail_count": 0,
            }
        state = task.get("state")

        base_response = {
            "is_complete": state == "complete",
            "is_waiting": state == "waiting",
            "is_burn_in": task.get("is_burn_in", False),
            "message": task.get("message", ""),
            "retry_after_seconds": task.get("retry_after_seconds", 1),
            "next_unlock_at": task.get("next_unlock_at"),
            "total_videos": task.get("total_videos", 0),
            "avg_sigma": task.get("avg_sigma", 0),
            "converged_count": task.get("converged_count", 0),
            "unconverged_count": task.get("unconverged_count", 0),
            "total_comparisons": task.get("total_comparisons", 0),
            "annotator_total_annotations": task.get("annotator_total_annotations", 0),
            "annotator_completed_tasks": task.get("annotator_completed_tasks", 0),
            "annotator_pool_progress": task.get("annotator_pool_progress", {}),
            "budget_complete": bool(run_state.get("budget_complete", False)),
            "full_complete": bool(run_state.get("full_complete", False)),
            "stalled_count": int(task.get("stalled_count", run_state.get("stalled_tail_count", 0) or 0)),
        }

        base_response["state"] = state
        if state in ("waiting", "complete", "blocked"):
            return base_response

        emotion_track = session_state.get("emotion_track", "elicitation")
        task_info = {
            "state": "assigned",
            "task_id": task["task_id"],
            "video1": task["video1"],
            "video2": task["video2"],
            "lock_expires_at": task.get("lock_expires_at"),
            "video1_url": VideoService.get_video_url(emotion_track, task["video1"]),
            "video2_url": VideoService.get_video_url(emotion_track, task["video2"]),
            "emotion_track": emotion_track,
            "annotator_id": session_state["annotator_id"],
            "dimension": session_state["dimension"],
            "pool_type": session_state.get("pool_type", ""),
            **base_response,
        }
        return task_info

    def submit_result(self, session_state, req_data, trueskill_mgr):
        task_id = req_data.get("task_id")
        result = req_data.get("result")
        response_time_ms = req_data.get("response_time_ms")

        if task_id is None:
            raise ValueError("Missing task_id.")
        try:
            task_id = int(task_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("task_id must be an integer.") from exc

        if result not in ["video1_greater", "draw", "video2_greater"]:
            raise ValueError("Invalid comparison result.")

        if response_time_ms is not None:
            response_time_ms = int(response_time_ms)

        return self.repository.submit_task_result(
            session_state["pool_type"],
            session_state["dimension"],
            session_state["annotator_pk"],
            task_id,
            result,
            trueskill_mgr,
            response_time_ms=response_time_ms,
        )

    def get_stats(self, session_state):
        return self.repository.get_dimension_stats_for(
            session_state["pool_type"], session_state["dimension"]
        )

    def get_mu_ranking(self, pool_type, dimension):
        """Return administrative online and offline score columns, including completed samples."""
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                SELECT video_filename, mu, sigma, offline_mu, offline_sigma, comparison_count, is_converged,
                       is_golden, golden_score, prior_mu
                FROM batch_items
                WHERE pool_type = %s AND dimension = %s
                ORDER BY mu DESC
                """,
                (pool_type, dimension),
            )
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description]
            results = [dict(zip(columns, row)) for row in rows]
            for item in results:
                if not item.get("is_golden") and item.get("mu") is not None:
                    item["mu"] = max(1.0, min(9.0, float(item["mu"])))
            return results

    def get_progress_estimate(self, pool_type, dimension, progress_estimator):
        """Legacy optional cost-estimation helper; not used by the current website stopping rule.
        
        Its budget/full estimates are heuristic and must never be interpreted as
        completed annotation or replace the offline candidate mean-sigma threshold."""
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                SELECT video_filename, mu, sigma, comparison_count, is_converged
                FROM batch_items
                WHERE pool_type = %s AND dimension = %s
                """,
                (pool_type, dimension),
            )
            columns = [desc[0] for desc in cur.description]
            items = [dict(zip(columns, row)) for row in cur.fetchall()]

            cur.execute(
                """
                SELECT COUNT(*) FROM comparison_results
                WHERE pool_type = %s AND dimension = %s
                """,
                (pool_type, dimension),
            )
            total_comparisons = int(cur.fetchone()[0] or 0)

        ratings_dict = {
            item.get("video_filename", str(i)): {
                "sigma": float(item.get("sigma", Config.TRUESKILL_SIGMA)),
                "mu": float(item.get("mu", Config.TRUESKILL_MU)),
            }
            for i, item in enumerate(items)
        }

        snapshot_conn = None
        try:
            if self.database.is_configured():
                snapshot_conn = self.database.connect()
        except Exception:
            pass

        try:
            return progress_estimator.estimate_remaining_comparisons(
                ratings_dict, total_comparisons,
                pool_type=pool_type, dimension=dimension, conn=snapshot_conn,
            )
        finally:
            if snapshot_conn is not None:
                try:
                    snapshot_conn.close()
                except Exception:
                    pass

    def get_annotator_stats(self, pool_type, dimension):
        """Return private per-study-ID annotation counts for the management view."""
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                SELECT
                    a.annotator_id,
                    cr.dimension,
                    COUNT(*) AS annotation_count,
                    COUNT(*) FILTER (WHERE cr.is_burn_in) AS burn_in_count
                FROM comparison_results cr
                JOIN annotators a ON cr.annotator_id = a.id
                WHERE cr.pool_type = %s AND cr.dimension = %s
                GROUP BY a.annotator_id, cr.dimension
                ORDER BY a.annotator_id, cr.dimension
                """,
                (pool_type, dimension),
            )
            columns = [desc[0] for desc in cur.description]
            rows = [dict(zip(columns, row)) for row in cur.fetchall()]

        result = {}
        for row in rows:
            aid = row["annotator_id"]
            dim = row["dimension"]
            count = row["annotation_count"]
            burn_in = row["burn_in_count"]
            if aid not in result:
                result[aid] = {"total": 0}
            result[aid][dim] = count
            result[aid]["total"] += count
            result[aid][f"{dim}_burn_in"] = burn_in
        return result

    def export_batch_json(self, session_state):
        pool_type = session_state.get("pool_type", "evoked")
        dimension = session_state["dimension"]
        snapshot = self.repository.export_dimension_snapshot(pool_type, dimension)
        return ExportService.export_snapshot(snapshot, pool_type, dimension)
