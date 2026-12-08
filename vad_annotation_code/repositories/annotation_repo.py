# Core repository: manages candidate selection queries, task locking, seed logic, and statistics.
"""Repository helpers for shared annotation state (v3, no batch concept)."""

from datetime import datetime
import logging

from config import Config


logger = logging.getLogger("annotation_repo")


class AnnotationRepository:
    """Encapsulates PostgreSQL reads and writes (v3, pool_type+dimension based)."""

    def __init__(self, database):
        self.database = database


    def ensure_annotator_and_seed(self, annotator_id, pool_type, dimension, seed_items):
        """Create/restore a pseudonymous annotator and seed the selected subtask transactionally.
        
        Use study IDs rather than names or emails. Runtime database records are
        private annotation data and are not bundled with the public source."""
        with self.database.transaction() as (_, cur):
            annotator = self._get_or_create_annotator(cur, annotator_id)
            self._seed_items(cur, pool_type, dimension, seed_items)
            stats = self.get_dimension_stats(cur, pool_type, dimension)

        return {
            "annotator_pk": annotator["id"],
            "annotator_total_annotations": annotator["total_annotations"],
            "annotator_completed_tasks": annotator.get("completed_tasks", 0),
            "dimension": dimension,
            "pool_type": pool_type,
            "total_videos": stats["total_videos"],
        }


    def expire_stale_tasks(self, cur, pool_type, dimension):
        cur.execute(
            """
            UPDATE comparison_tasks
            SET status = 'expired'
            WHERE pool_type = %s
              AND dimension = %s
              AND status = 'pending'
              AND lock_expires_at <= CURRENT_TIMESTAMP
            """,
            (pool_type, dimension),
        )
        cur.execute(
            """
            UPDATE batch_items
            SET lock_owner_task_id = NULL,
                lock_expires_at = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE pool_type = %s
              AND dimension = %s
              AND lock_expires_at <= CURRENT_TIMESTAMP
            """,
            (pool_type, dimension),
        )


    def get_pending_task(self, cur, pool_type, dimension, annotator_pk):
        cur.execute(
            """
            SELECT id, video1, video2, lock_expires_at, is_burn_in
            FROM comparison_tasks
            WHERE pool_type = %s
              AND dimension = %s
              AND annotator_id = %s
              AND status = 'pending'
              AND lock_expires_at > CURRENT_TIMESTAMP
            ORDER BY assigned_at DESC
            LIMIT 1
            """,
            (pool_type, dimension, annotator_pk),
        )
        row = self._fetchone_dict(cur)
        if row is None:
            return None
        return {
            "task_id": row["id"],
            "video1": row["video1"],
            "video2": row["video2"],
            "lock_expires_at": row["lock_expires_at"],
            "is_burn_in": bool(row["is_burn_in"]),
        }


    def get_candidate_items(self,cur,pool_type,dimension):
        cur.execute("""SELECT * FROM batch_items WHERE pool_type=%s AND dimension=%s
            AND NOT is_golden AND status='active' AND comparison_count < %s
            AND (lock_expires_at IS NULL OR lock_expires_at<=CURRENT_TIMESTAMP)
            ORDER BY sigma DESC,comparison_count,video_filename LIMIT %s""",
            (pool_type,dimension,Config.MAX_TOTAL_COMPARISONS,Config.PAIR_CANDIDATE_LIMIT))
        return self._fetchall_dict(cur)

    def get_golden_candidate_items(self, cur, pool_type, dimension):
        cur.execute(
            """
            SELECT
                id,
                video_filename,
                pool_type,
                dimension,
                mu,
                sigma,
                comparison_count,
                COALESCE(unique_opponent_count, 0) AS unique_opponent_count,
                is_converged,
                COALESCE(is_budget_ready, FALSE) AS is_budget_ready,
                COALESCE(is_full_ready, FALSE) AS is_full_ready,
                COALESCE(is_stalled, FALSE) AS is_stalled,
                is_golden,
                golden_score,
                prior_mu
            FROM batch_items
            WHERE pool_type = %s
              AND dimension = %s
              AND is_golden = TRUE
              AND (lock_expires_at IS NULL OR lock_expires_at <= CURRENT_TIMESTAMP)
              AND status = 'active'
            ORDER BY golden_score
            """,
            (pool_type, dimension),
        )
        return self._fetchall_dict(cur)


    def get_comparison_history(self,cur,pool_type,dimension):
        cur.execute("""SELECT video1,video2,result,is_burn_in FROM comparison_results
            WHERE pool_type=%s AND dimension=%s AND NOT is_burn_in AND weight>0
            ORDER BY created_at DESC""",(pool_type,dimension))
        return self._fetchall_dict(cur)

    def get_pair_total_counts(self, cur, pool_type, dimension):
        cur.execute(
            """
            SELECT video1, video2, COUNT(*) AS total_count
            FROM comparison_results
            WHERE pool_type = %s
              AND dimension = %s
            GROUP BY video1, video2
            """,
            (pool_type, dimension),
        )
        rows = self._fetchall_dict(cur)
        counts = {}
        for row in rows:
            key = frozenset((row.get("video1", ""), row.get("video2", "")))
            counts[key] = int(row.get("total_count") or 0)
        return counts

    def get_annotator_comparison_history(self, cur, pool_type, dimension, annotator_pk):
        """Read this annotator/subtask history for unseen practice-pair selection."""
        cur.execute(
            """
            SELECT video1, video2, result
            FROM comparison_results
            WHERE pool_type = %s
              AND dimension = %s
              AND annotator_id = %s
            ORDER BY created_at DESC
            LIMIT 50
            """,
            (pool_type, dimension, annotator_pk),
        )
        return self._fetchall_dict(cur)


    def create_task_and_lock(self, cur, pool_type, dimension, annotator_pk, pair, is_burn_in=False, allow_golden_partner=False):
        """Lock both samples and create one pending task in a shared transaction.
        
        SKIP LOCKED avoids assigning samples already taken by another annotator;
        a lock expires after TASK_LOCK_SECONDS if the browser does not submit."""
        if is_burn_in:
            cur.execute(
                """
                SELECT id, video_filename
                FROM batch_items
                WHERE pool_type = %s
                  AND dimension = %s
                  AND video_filename IN (%s, %s)
                  AND is_golden = TRUE
                  AND golden_score IS NOT NULL
                  AND (lock_expires_at IS NULL OR lock_expires_at <= CURRENT_TIMESTAMP)
                  AND status = 'active'
                ORDER BY video_filename
                FOR UPDATE SKIP LOCKED
                """,
                (pool_type, dimension, pair[0], pair[1]),
            )
        else:
            if allow_golden_partner:
                cur.execute(
                    """
                    SELECT id, video_filename
                    FROM batch_items
                    WHERE pool_type = %s
                      AND dimension = %s
                      AND video_filename IN (%s, %s)
                      AND (
                            (
                                is_golden = TRUE
                                AND golden_score IS NOT NULL
                            )
                            OR
                            (
                                NOT is_golden AND comparison_count < %s
                            )
                      )
                      AND (lock_expires_at IS NULL OR lock_expires_at <= CURRENT_TIMESTAMP)
                      AND status = 'active'
                    ORDER BY video_filename
                    FOR UPDATE SKIP LOCKED
                    """,
                    (pool_type, dimension, pair[0], pair[1], Config.MAX_TOTAL_COMPARISONS),
                )
            else:
                cur.execute(
                    """
                    SELECT id, video_filename
                    FROM batch_items
                    WHERE pool_type = %s
                      AND dimension = %s
                      AND video_filename IN (%s, %s)
                      AND NOT is_golden AND comparison_count < %s
                      AND (lock_expires_at IS NULL OR lock_expires_at <= CURRENT_TIMESTAMP)
                      AND status = 'active'
                    ORDER BY video_filename
                    FOR UPDATE SKIP LOCKED
                    """,
                    (pool_type, dimension, pair[0], pair[1], Config.MAX_TOTAL_COMPARISONS),
                )
        locked_rows = self._fetchall_dict(cur)
        if len(locked_rows) != 2:
            return None

        cur.execute(
            """
            INSERT INTO comparison_tasks (
                pool_type, dimension, annotator_id, video1, video2, status, is_burn_in,
                assigned_at, lock_expires_at
            )
            VALUES (
                %s, %s, %s, %s, %s, 'pending', %s, CURRENT_TIMESTAMP,
                CURRENT_TIMESTAMP + %s::interval
            )
            RETURNING id, lock_expires_at
            """,
            (
                pool_type,
                dimension,
                annotator_pk,
                pair[0],
                pair[1],
                is_burn_in,
                f"{Config.TASK_LOCK_SECONDS} seconds",
            ),
        )
        task_row = cur.fetchone()
        task_id = task_row[0]
        lock_expires_at = task_row[1]

        cur.execute(
            """
            UPDATE batch_items
            SET lock_owner_task_id = %s,
                lock_expires_at = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE id IN (%s, %s)
            """,
            (
                task_id,
                lock_expires_at,
                locked_rows[0]["id"],
                locked_rows[1]["id"],
            ),
        )

        return {
            "task_id": task_id,
            "video1": pair[0],
            "video2": pair[1],
            "lock_expires_at": lock_expires_at,
            "is_burn_in": is_burn_in,
        }


    def allocate_task(self, pool_type, dimension, annotator_pk, allocator):
        """Resume/allocate a pair while respecting practice stage, shared locks and offline completion.
        
        Completion is checked before returning old pending tasks. The selected route
        is persisted separately from the intended 50/30/20 mixture for later audits."""
        max_attempts = max(1, Config.TASK_ALLOCATION_MAX_RETRIES)

        with self.database.transaction() as (_, cur):
            self.expire_stale_tasks(cur, pool_type, dimension)

            annotator = self._get_annotator_by_id(cur, annotator_pk)
            if annotator is None:
                raise ValueError("Annotator not found.")
            if annotator.get("status") == "banned":
                raise ValueError("This annotator account is restricted. Please contact the administrator.")

            completed_tasks = int(annotator.get("completed_tasks", 0))

            burn_in_count = self.count_burn_in_tasks(
                cur, annotator_pk, pool_type, dimension
            )
            in_burn_in = burn_in_count < Config.BURN_IN_MIN_TASKS

            if self.get_dimension_stats(cur,pool_type,dimension)["full_complete"]:
                return {**self.get_allocation_state(cur,pool_type,dimension),
                        "annotator_total_annotations":annotator["total_annotations"],
                        "annotator_completed_tasks":completed_tasks}
            pending_task = self.get_pending_task(cur, pool_type, dimension, annotator_pk)
            if pending_task:
                stats = self.get_dimension_stats(cur, pool_type, dimension)
                annotator_total = annotator["total_annotations"]
                return {
                    "state": "assigned",
                    "annotator_total_annotations": annotator_total,
                    "annotator_completed_tasks": completed_tasks,
                    "annotator_pool_progress": self.get_annotator_pool_progress(annotator_pk),
                    **pending_task,
                    **stats,
                }

            task = None
            is_burn_in = False

            attempted_pair_keys = set()
            for _ in range(max_attempts):
                candidates = self.get_candidate_items(cur, pool_type, dimension)

                if in_burn_in:
                    history = self.get_annotator_comparison_history(
                        cur, pool_type, dimension, annotator_pk
                    )
                    pair_total_counts = self.get_pair_total_counts(cur, pool_type, dimension)
                    if attempted_pair_keys:
                        history = history + [
                            {"video1": tuple(pair_key)[0], "video2": tuple(pair_key)[1]}
                            for pair_key in attempted_pair_keys
                        ]
                    golden_candidates = self.get_golden_candidate_items(
                        cur, pool_type, dimension
                    )
                    all_candidates = golden_candidates + candidates
                else:
                    history = self.get_comparison_history(cur, pool_type, dimension)
                    pair_total_counts = self.get_pair_total_counts(cur, pool_type, dimension)
                    golden_candidates = self.get_golden_candidate_items(
                        cur, pool_type, dimension
                    )
                    all_candidates = candidates + golden_candidates

                logger.info(
                    "allocate_task pool=%s dim=%s annotator=%s in_burn_in=%s burn_in_count=%s candidates=%s golden_candidates=%s history=%s attempted_pairs=%s",
                    pool_type,
                    dimension,
                    annotator_pk,
                    in_burn_in,
                    burn_in_count,
                    len(candidates),
                    len(golden_candidates),
                    len(history),
                    len(attempted_pair_keys),
                )

                stats_for_allocator = self.get_dimension_stats(cur, pool_type, dimension)
                try:
                    result = allocator.select_pair(
                        all_candidates,
                        history,
                        burn_in_count,
                        dimension_stats=stats_for_allocator,
                        pair_total_counts=pair_total_counts,
                    )
                except TypeError:
                    try:
                        result = allocator.select_pair(
                            all_candidates,
                            history,
                            burn_in_count,
                            pair_total_counts=pair_total_counts,
                        )
                    except TypeError:
                        try:
                            result = allocator.select_pair(
                                all_candidates,
                                history,
                                burn_in_count,
                                dimension_stats=stats_for_allocator,
                            )
                        except TypeError:
                            result = allocator.select_pair(all_candidates, history, burn_in_count)
                if result is None:
                    logger.warning(
                        "allocate_task allocator returned None pool=%s dim=%s annotator=%s available_candidates=%s total_videos=%s current_ingest_batch_id=%s total_comparisons=%s",
                        pool_type,
                        dimension,
                        annotator_pk,
                        len(candidates),
                        (stats_for_allocator or {}).get("total_videos", 0),
                        (stats_for_allocator or {}).get("current_ingest_batch_id"),
                        (stats_for_allocator or {}).get("total_comparisons", 0),
                    )
                    break

                pair_video_a, pair_video_b, is_burn_in = result
                pair_key = frozenset((pair_video_a, pair_video_b))
                if in_burn_in and pair_key in attempted_pair_keys:
                    logger.warning(
                        "allocate_task repeated burn-in pair blocked pool=%s dim=%s pair=%s",
                        pool_type,
                        dimension,
                        tuple(pair_key),
                    )
                    break
                if in_burn_in:
                    attempted_pair_keys.add(pair_key)
                golden_names = {x["video_filename"] for x in golden_candidates}
                allow_golden_partner = not is_burn_in and bool({pair_video_a,pair_video_b} & golden_names)

                task = self.create_task_and_lock(
                    cur, pool_type, dimension, annotator_pk,
                    (pair_video_a, pair_video_b), is_burn_in,
                    allow_golden_partner=allow_golden_partner,
                )
                if task is not None:
                    cur.execute("UPDATE comparison_tasks SET routing_strategy=%s WHERE id=%s",
                                (getattr(allocator,"last_route",None),task["task_id"]))
                    logger.info(
                        "allocate_task lock success task_id=%s pool=%s dim=%s pair=%s vs %s burn_in=%s allow_golden_partner=%s",
                        task.get("task_id"),
                        pool_type,
                        dimension,
                        pair_video_a,
                        pair_video_b,
                        is_burn_in,
                        allow_golden_partner,
                    )
                    break
                logger.warning(
                    "allocate_task lock failed pool=%s dim=%s pair=%s vs %s burn_in=%s allow_golden_partner=%s",
                    pool_type,
                    dimension,
                    pair_video_a,
                    pair_video_b,
                    is_burn_in,
                    allow_golden_partner,
                )

            stats = self.get_dimension_stats(cur, pool_type, dimension)
            annotator_total = annotator["total_annotations"]
            if task is not None:
                return {
                    "state": "assigned",
                    "annotator_total_annotations": annotator_total,
                    "annotator_completed_tasks": completed_tasks,
                    "annotator_pool_progress": self.get_annotator_pool_progress(annotator_pk),
                    **task,
                    **stats,
                }

            if in_burn_in:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS total_golden,
                        COUNT(*) FILTER (WHERE golden_score IS NULL) AS null_golden_score,
                        COUNT(*) FILTER (WHERE golden_score IS NOT NULL) AS has_golden_score
                    FROM batch_items
                    WHERE pool_type = %s AND dimension = %s AND is_golden = TRUE
                    """,
                    (pool_type, dimension),
                )
                gold_stats = self._fetchone_dict(cur) or {}
                total_golden = int(gold_stats.get("total_golden") or 0)
                null_golden = int(gold_stats.get("null_golden_score") or 0)
                has_golden = int(gold_stats.get("has_golden_score") or 0)
                golden_candidates = self.get_golden_candidate_items(cur, pool_type, dimension)
                recent_set = {
                    frozenset((entry.get("video1", ""), entry.get("video2", "")))
                    for entry in self.get_annotator_comparison_history(cur, pool_type, dimension, annotator_pk)
                }

                def _count_pairs(min_gap):
                    total_pairs = 0
                    unused_pairs = 0
                    for i in range(len(golden_candidates)):
                        for j in range(i + 1, len(golden_candidates)):
                            gap = abs(float(golden_candidates[i]["golden_score"]) - float(golden_candidates[j]["golden_score"]))
                            if gap < min_gap:
                                continue
                            total_pairs += 1
                            pair_key = frozenset((golden_candidates[i]["video_filename"], golden_candidates[j]["video_filename"]))
                            if pair_key not in recent_set:
                                unused_pairs += 1
                    return total_pairs, unused_pairs

                pairs_gap_3, unused_gap_3 = _count_pairs(Config.BURN_IN_SCORE_GAP_THRESHOLD)
                pairs_gap_2_5, unused_gap_2_5 = _count_pairs(Config.BURN_IN_SCORE_GAP_FALLBACK_1)
                pairs_gap_2_0, unused_gap_2_0 = _count_pairs(Config.BURN_IN_SCORE_GAP_FALLBACK_2)

                return {
                    "state": "waiting",
                    "message": (
                        "No lockable anchor pair is currently available for burn-in."
                        f"[diagnostic: {total_golden} anchors, "
                        f"{has_golden} with golden_score, "
                        f"{null_golden} missing golden_score; "
                        f"Δ≥{Config.BURN_IN_SCORE_GAP_THRESHOLD:.1f}: {pairs_gap_3} pairs / {unused_gap_3} unseen; "
                        f"Δ≥{Config.BURN_IN_SCORE_GAP_FALLBACK_1:.1f}: {pairs_gap_2_5} pairs / {unused_gap_2_5} unseen; "
                        f"Δ≥{Config.BURN_IN_SCORE_GAP_FALLBACK_2:.1f}: {pairs_gap_2_0} pairs / {unused_gap_2_0} unseen]"
                    ),
                    "retry_after_seconds": 2,
                    "next_unlock_at": None,
                    "annotator_total_annotations": annotator_total,
                    "annotator_completed_tasks": completed_tasks,
                "annotator_pool_progress": self.get_annotator_pool_progress(annotator_pk),
                    **stats,
                }

            state = self.get_allocation_state(cur, pool_type, dimension)
            return {
                **state,
                "annotator_total_annotations": annotator_total,
                "annotator_completed_tasks": completed_tasks,
                "annotator_pool_progress": self.get_annotator_pool_progress(annotator_pk),
                **stats,
            }


    def get_allocation_state(self,cur,pool_type,dimension):
        stats = self.get_dimension_stats(cur,pool_type,dimension)
        if stats["full_complete"]:
            return {"state":"complete","message":"Global offline candidate mean uncertainty is below the stopping threshold.","retry_after_seconds":0,"next_unlock_at":None}
        cur.execute("""SELECT COUNT(*) FILTER (WHERE comparison_count<%s) FROM batch_items
            WHERE pool_type=%s AND dimension=%s AND NOT is_golden AND status='active'""",
            (Config.MAX_TOTAL_COMPARISONS,pool_type,dimension))
        eligible = int(cur.fetchone()[0] or 0)
        if not eligible:
            return {"state":"blocked","message":"No assignable candidates remain. Run offline BPA and inspect graph/coverage; this is not a convergence result.","retry_after_seconds":0,"next_unlock_at":None}
        return {"state":"waiting","message":"No eligible unlocked pair is currently available. Retry after other tasks finish or inspect the routing diagnostics.","retry_after_seconds":2,"next_unlock_at":None}


    def get_task_for_submit(self, cur, task_id, annotator_pk):
        cur.execute(
            """
            SELECT id, pool_type, dimension, annotator_id, video1, video2, status,
                   lock_expires_at, is_burn_in
            FROM comparison_tasks
            WHERE id = %s AND annotator_id = %s
            FOR UPDATE
            """,
            (task_id, annotator_pk),
        )
        task = self._fetchone_dict(cur)
        if task is None:
            return None
        if task["lock_expires_at"] <= datetime.now(task["lock_expires_at"].tzinfo):
            return None
        return task

    def lock_items_for_task(self, cur, pool_type, dimension, video1, video2):
        cur.execute(
            """
            SELECT
                video_filename,
                mu,
                sigma,
                comparison_count,
                COALESCE(unique_opponent_count, 0) AS unique_opponent_count,
                is_converged,
                COALESCE(is_budget_ready, FALSE) AS is_budget_ready,
                COALESCE(is_full_ready, FALSE) AS is_full_ready,
                COALESCE(is_stalled, FALSE) AS is_stalled,
                is_golden,
                golden_score,
                prior_mu
            FROM batch_items
            WHERE pool_type = %s
              AND dimension = %s
              AND video_filename IN (%s, %s)
            ORDER BY video_filename
            FOR UPDATE
            """,
            (pool_type, dimension, video1, video2),
        )
        return self._fetchall_dict(cur)

    def update_item_rating(self,cur,pool_type,dimension,item,new_rating):
        # Provisional online state never decides final completion.
        cur.execute("""UPDATE batch_items SET mu=%s,sigma=%s,
            comparison_count=comparison_count+1,last_compared_at=CURRENT_TIMESTAMP,
            lock_owner_task_id=NULL,lock_expires_at=NULL,updated_at=CURRENT_TIMESTAMP
            WHERE pool_type=%s AND dimension=%s AND video_filename=%s""",
            (new_rating[0],new_rating[1],pool_type,dimension,item["video_filename"]))


    def insert_result(self, cur, task, result, old_r1, old_r2, new_r1, new_r2,
                      is_burn_in=False, response_time_ms=None):
        cur.execute(
            """
            INSERT INTO comparison_results (
                task_id, pool_type, dimension, annotator_id, video1, video2, result,
                is_burn_in, response_time_ms, weight,
                video1_mu_before, video1_sigma_before,
                video2_mu_before, video2_sigma_before,
                video1_mu_after, video1_sigma_after,
                video2_mu_after, video2_sigma_after,
                created_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                CURRENT_TIMESTAMP
            )
            """,
            (
                task["id"],
                task["pool_type"],
                task["dimension"],
                task["annotator_id"],
                task["video1"],
                task["video2"],
                result,
                is_burn_in,
                response_time_ms,
                1.0,
                old_r1[0],
                old_r1[1],
                old_r2[0],
                old_r2[1],
                new_r1[0],
                new_r1[1],
                new_r2[0],
                new_r2[1],
            ),
        )

    def complete_task(self, cur, task_id):
        cur.execute(
            """
            UPDATE comparison_tasks
            SET status = 'submitted',
                submitted_at = CURRENT_TIMESTAMP
            WHERE id = %s
            """,
            (task_id,),
        )

    def increment_annotator_stats(self, cur, annotator_pk, is_burn_in=False):
        if is_burn_in:
            cur.execute(
                """
                UPDATE annotators
                SET completed_tasks = completed_tasks + 1,
                    last_seen_at = CURRENT_TIMESTAMP
                WHERE id = %s
                RETURNING total_annotations, completed_tasks, trust_weight, status
                """,
                (annotator_pk,),
            )
        else:
            cur.execute(
                """
                UPDATE annotators
                SET total_annotations = total_annotations + 1,
                    completed_tasks = completed_tasks + 1,
                    last_seen_at = CURRENT_TIMESTAMP
                WHERE id = %s
                RETURNING total_annotations, completed_tasks, trust_weight, status
                """,
                (annotator_pk,),
            )
        row = cur.fetchone()
        if row is None:
            return {"total_annotations": 0, "completed_tasks": 0,
                    "trust_weight": 1.0, "status": "active"}
        return {
            "total_annotations": int(row[0]),
            "completed_tasks": int(row[1]),
            "trust_weight": float(row[2]),
            "status": row[3],
        }


    def _check_burn_in_result(self, cur, annotator_pk, task, result):
        """Compare a practice answer with the fixed human Anchor ordering.
        
        Clear-gap practice items receive correctness feedback; lower-gap fallback
        items are accepted for practice. This is not an annotator exclusion rule
        and practice rows do not enter the global MAP likelihood."""
        pool_type = task["pool_type"]
        dimension = task["dimension"]
        cur.execute(
            """
            SELECT video_filename, golden_score
            FROM batch_items
            WHERE pool_type = %s
              AND dimension = %s
              AND video_filename IN (%s, %s)
              AND is_golden = TRUE
            """,
            (pool_type, dimension, task["video1"], task["video2"]),
        )
        golden_rows = self._fetchall_dict(cur)
        if len(golden_rows) != 2:
            return True, {"is_golden": False, "passed": True}

        score_map = {r["video_filename"]: float(r["golden_score"]) for r in golden_rows}
        score_a = score_map.get(task["video1"], 0)
        score_b = score_map.get(task["video2"], 0)
        gap = abs(score_a - score_b)

        correct_answer = "draw"
        if score_a > score_b:
            correct_answer = "video1_greater"
        elif score_b > score_a:
            correct_answer = "video2_greater"

        details = {
            "is_golden": True,
            "golden_score_a": score_a,
            "golden_score_b": score_b,
            "correct_answer": correct_answer,
            "gap": gap,
            "low_gap": gap < Config.BURN_IN_SCORE_GAP_THRESHOLD,
        }

        if gap < Config.BURN_IN_SCORE_GAP_THRESHOLD:
            details["passed"] = True
            return True, details

        if result == "video1_greater":
            passed = score_a > score_b
        elif result == "video2_greater":
            passed = score_b > score_a
        elif result == "draw":
            passed = gap < 1.0
        else:
            passed = True

        details["passed"] = passed
        return passed, details


    def submit_task_result(self, pool_type, dimension, annotator_pk, task_id, result,
                           trueskill_mgr, response_time_ms=None):
        """Validate ownership/subtask, update online state and persist one response atomically.
        
        Ordinary responses use the same TrueSkill rule on every route, then restore
        Anchors to their fixed states. Practice responses leave ratings unchanged.
        Pending responses after offline completion expire without adding new evidence."""
        burn_in_feedback = None

        with self.database.transaction() as (_, cur):
            self.expire_stale_tasks(cur, pool_type, dimension)
            task = self.get_task_for_submit(cur, task_id, annotator_pk)
            if task is None:
                raise ValueError("The task does not exist, has expired, or does not belong to the current annotator.")
            if task["status"] != "pending":
                raise ValueError("This task has already been submitted and cannot be submitted twice.")

            if task["pool_type"] != pool_type or task["dimension"] != dimension:
                raise ValueError("This task belongs to a different subtask. Refresh the annotation page.")
            is_burn_in = bool(task["is_burn_in"])

            items = self.lock_items_for_task(
                cur, pool_type, dimension, task["video1"], task["video2"]
            )
            if len(items) != 2:
                raise ValueError("The samples associated with this task do not exist or can no longer be locked.")

            # Offline completion can occur while this browser is watching a pending pair.
            cur.execute("SELECT full_complete FROM dimension_run_state WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))
            completion = cur.fetchone()
            if completion and completion[0]:
                cur.execute("UPDATE comparison_tasks SET status='expired' WHERE id=%s",(task_id,))
                cur.execute("UPDATE batch_items SET lock_owner_task_id=NULL,lock_expires_at=NULL WHERE lock_owner_task_id=%s",(task_id,))
                return {"state":"complete","is_complete":True,"message":"This subtask completed during the pending comparison."}

            if is_burn_in:
                _, details = self._check_burn_in_result(
                    cur, annotator_pk, task, result
                )
                burn_in_feedback = details

            item1 = next(item for item in items if item["video_filename"] == task["video1"])
            item2 = next(item for item in items if item["video_filename"] == task["video2"])
            old_r1 = (item1["mu"], item1["sigma"])
            old_r2 = (item2["mu"], item2["sigma"])

            if not is_burn_in:
                new_r1, new_r2 = trueskill_mgr.update_ratings(old_r1, old_r2, result)

                if item1.get("is_golden"):
                    new_r1 = old_r1
                if item2.get("is_golden"):
                    new_r2 = old_r2

                self.update_item_rating(cur, pool_type, dimension, item1, new_r1)
                self.update_item_rating(cur, pool_type, dimension, item2, new_r2)
            else:
                new_r1, new_r2 = old_r1, old_r2
            self.insert_result(
                cur, task, result, old_r1, old_r2, new_r1, new_r2,
                is_burn_in=is_burn_in, response_time_ms=response_time_ms,
            )
            self.complete_task(cur, task_id)
            cur.execute("UPDATE batch_items SET lock_owner_task_id=NULL,lock_expires_at=NULL WHERE lock_owner_task_id=%s",(task_id,))
            annotator_info = self.increment_annotator_stats(cur, annotator_pk, is_burn_in=is_burn_in)
            stats = self.get_dimension_stats(cur, pool_type, dimension)

        response_data = {
            "task_id": task_id,
            "video1": task["video1"],
            "video2": task["video2"],
            "is_burn_in": is_burn_in,
            "annotator_total_annotations": annotator_info["total_annotations"],
            "annotator_completed_tasks": annotator_info["completed_tasks"],
            "annotator_status": annotator_info["status"],
            "annotator_pool_progress": self.get_annotator_pool_progress(annotator_pk),
            "new_ratings": {
                "video1": {"mu": round(new_r1[0], 2), "sigma": round(new_r1[1], 2)},
                "video2": {"mu": round(new_r2[0], 2), "sigma": round(new_r2[1], 2)},
            },
            "stats": stats,
        }

        if burn_in_feedback is not None:
            response_data["burn_in_feedback"] = burn_in_feedback

        return response_data


    def export_dimension_snapshot(self, pool_type, dimension):
        with self.database.transaction() as (_, cur):
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            cur.execute(
                """
                SELECT video_filename, pool_type, dimension,
                       reference_score, prior_mu, is_golden, golden_score,
                       offline_mu AS mu, offline_sigma AS sigma, mu AS online_mu, sigma AS online_sigma, comparison_count, COALESCE(unique_opponent_count, 0) AS unique_opponent_count,
                       is_converged, COALESCE(is_budget_ready, FALSE) AS is_budget_ready,
                       COALESCE(is_full_ready, FALSE) AS is_full_ready, COALESCE(is_stalled, FALSE) AS is_stalled,
                       lock_owner_task_id, lock_expires_at, last_compared_at, status
                FROM batch_items
                WHERE pool_type = %s AND dimension = %s
                ORDER BY video_filename
                """,
                (pool_type, dimension),
            )
            items = self._fetchall_dict(cur)
            cur.execute(
                """
                SELECT id, task_id, annotator_id, video1, video2, result,
                       is_burn_in, response_time_ms, weight,
                       video1_mu_before, video1_sigma_before,
                       video2_mu_before, video2_sigma_before,
                       video1_mu_after, video1_sigma_after,
                       video2_mu_after, video2_sigma_after, created_at
                FROM comparison_results
                WHERE pool_type = %s AND dimension = %s
                ORDER BY created_at
                """,
                (pool_type, dimension),
            )
            results = self._fetchall_dict(cur)
            cur.execute(
                """
                SELECT id, annotator_id, video1, video2, status, is_burn_in,
                       assigned_at, lock_expires_at
                FROM comparison_tasks
                WHERE pool_type = %s
                  AND dimension = %s
                  AND status = 'pending'
                ORDER BY assigned_at
                """,
                (pool_type, dimension),
            )
            pending = self._fetchall_dict(cur)
            stats = self.get_dimension_stats(cur,pool_type,dimension)
        return {
            "pool_type": pool_type,
            "dimension": dimension,
            "ratings": items,
            "last_offline_run":stats.get("last_offline_run"),
            "comparison_results": results,
            "pending_tasks_summary": pending,
        }


    def get_dimension_run_state_for_current(self, pool_type, dimension):
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                SELECT pool_type, dimension, budget_complete, full_complete, stalled_tail_count, updated_at
                FROM dimension_run_state
                WHERE pool_type = %s AND dimension = %s
                """,
                (pool_type, dimension),
            )
            state = self._fetchone_dict(cur)
            return state or {
                "budget_complete": False,
                "full_complete": False,
                "stalled_tail_count": 0,
            }

    def get_dimension_stats_for(self, pool_type, dimension):
        with self.database.transaction() as (_, cur):
            return self.get_dimension_stats(cur, pool_type, dimension)

    def get_dimension_stats(self,cur,pool_type,dimension):
        """Report online statistics separately from the last offline run and completion state."""
        cur.execute("""SELECT COUNT(*) AS total_videos,
            COUNT(*) FILTER (WHERE NOT is_golden) AS candidate_count,
            COUNT(*) FILTER (WHERE is_golden) AS anchor_count,
            AVG(sigma) FILTER (WHERE NOT is_golden) AS online_avg_sigma,
            AVG(offline_sigma) FILTER (WHERE NOT is_golden) AS avg_sigma,
            COUNT(*) FILTER (WHERE NOT is_golden AND is_converged) AS converged_count,
            COUNT(*) FILTER (WHERE NOT is_golden AND NOT is_converged) AS unconverged_count,
            (SELECT COUNT(*) FROM comparison_results WHERE pool_type=%s AND dimension=%s AND NOT is_burn_in) AS total_comparisons
            FROM batch_items WHERE pool_type=%s AND dimension=%s""",(pool_type,dimension,pool_type,dimension))
        stats = self._fetchone_dict(cur) or {}
        cur.execute("SELECT full_complete FROM dimension_run_state WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))
        row = cur.fetchone()
        stats["full_complete"] = bool(row and row[0])
        stats["stopping_threshold"] = Config.FISHER_SIGMA_THRESHOLD
        cur.execute("""SELECT metadata FROM mle_snapshots WHERE pool_type=%s AND dimension=%s
            ORDER BY created_at DESC,id DESC LIMIT 1""",(pool_type,dimension))
        row = cur.fetchone()
        import json
        stats["last_offline_run"] = (row[0] if isinstance(row[0],dict) else json.loads(row[0])) if row else None
        return stats


    def get_annotator_dimension_stats(self, pool_type, dimension, annotator_pk):
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                SELECT annotator_id, pool_type, dimension, eta, effective_weight, last_nightly_at
                FROM annotator_dimension_stats
                WHERE annotator_id = %s AND pool_type = %s AND dimension = %s
                """,
                (annotator_pk, pool_type, dimension),
            )
            return self._fetchone_dict(cur)

    def upsert_annotator_dimension_stats(self, annotator_pk, pool_type, dimension, eta, effective_weight):
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                INSERT INTO annotator_dimension_stats (annotator_id, pool_type, dimension, eta, effective_weight, last_nightly_at)
                VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (annotator_id, pool_type, dimension)
                DO UPDATE SET eta = EXCLUDED.eta, effective_weight = EXCLUDED.effective_weight, last_nightly_at = CURRENT_TIMESTAMP
                """,
                (annotator_pk, pool_type, dimension, eta, effective_weight),
            )

    def get_dimension_run_state(self, pool_type, dimension):
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                SELECT pool_type, dimension, budget_complete, full_complete, stalled_tail_count, updated_at
                FROM dimension_run_state
                WHERE pool_type = %s AND dimension = %s
                """,
                (pool_type, dimension),
            )
            return self._fetchone_dict(cur)

    def upsert_dimension_run_state(self, pool_type, dimension, budget_complete, full_complete, stalled_tail_count):
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                INSERT INTO dimension_run_state (pool_type, dimension, budget_complete, full_complete, stalled_tail_count, updated_at)
                VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (pool_type, dimension)
                DO UPDATE SET budget_complete = EXCLUDED.budget_complete,
                              full_complete = EXCLUDED.full_complete,
                              stalled_tail_count = EXCLUDED.stalled_tail_count,
                              updated_at = CURRENT_TIMESTAMP
                """,
                (pool_type, dimension, budget_complete, full_complete, stalled_tail_count),
            )

    def _get_annotator_by_id(self, cur, annotator_pk):
        cur.execute(
            """
            SELECT id, annotator_id, total_annotations, completed_tasks,
                   trust_weight, status
            FROM annotators
            WHERE id = %s
            """,
            (annotator_pk,),
        )
        return self._fetchone_dict(cur)

    def get_annotator_pool_progress(self, annotator_pk):
        with self.database.transaction() as (_, cur):
            cur.execute(
                """
                SELECT
                    cr.pool_type,
                    COUNT(*) AS completed_pairs
                FROM comparison_results cr
                WHERE cr.annotator_id = %s
                  AND cr.is_burn_in = FALSE
                GROUP BY cr.pool_type
                ORDER BY cr.pool_type
                """,
                (annotator_pk,),
            )
            rows = self._fetchall_dict(cur)

        progress = {"evoked": 0, "expressed": 0, "total": 0}
        for row in rows:
            pool_type = row.get("pool_type")
            completed_pairs = int(row.get("completed_pairs") or 0)
            if pool_type in progress:
                progress[pool_type] = completed_pairs
                progress["total"] += completed_pairs
        return progress

    def get_annotator_total_annotations(self, cur, annotator_pk):
        cur.execute(
            """
            SELECT total_annotations
            FROM annotators
            WHERE id = %s
            """,
            (annotator_pk,),
        )
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def count_burn_in_tasks(self, cur, annotator_pk, pool_type, dimension):
        """Count completed practice responses for this annotator/perspective/dimension."""
        cur.execute(
            """
            SELECT COUNT(*) FROM comparison_results
            WHERE annotator_id = %s AND pool_type = %s AND dimension = %s AND is_burn_in = TRUE
            """,
            (annotator_pk, pool_type, dimension),
        )
        return int(cur.fetchone()[0])


    def _get_or_create_annotator(self, cur, annotator_id):
        cur.execute(
            """
            INSERT INTO annotators (
                annotator_id, total_annotations, completed_tasks,
                trust_weight, status, created_at, last_seen_at
            )
            VALUES (%s, 0, 0, 1.0, 'active', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT (annotator_id)
            DO UPDATE SET last_seen_at = CURRENT_TIMESTAMP
            RETURNING id, total_annotations, completed_tasks, trust_weight, status
            """,
            (annotator_id,),
        )
        row = cur.fetchone()
        return {
            "id": row[0],
            "total_annotations": int(row[1]),
            "completed_tasks": int(row[2]),
            "trust_weight": float(row[3]),
            "status": row[4],
        }

    def _seed_items(self, cur, pool_type, dimension, seed_items):
        """Upsert sample metadata without resetting accumulated ordinary-sample ratings.
        
        Adding new samples reopens the subtask; existing comparison IDs are never
        automatically renumbered. Paths and participant identities must not be
        encoded into sample IDs."""
        cur.execute("SELECT COUNT(*) FROM batch_items WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))
        before = int(cur.fetchone()[0])
        for item in seed_items:
            cur.execute(
                """
                INSERT INTO batch_items (
                    video_filename, pool_type, dimension,
                    reference_score, prior_mu, is_golden, golden_score,
                    mu, sigma, comparison_count, is_converged, ingest_batch_id, status,
                    created_at, updated_at
                )
                VALUES (
                    %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, 0, FALSE, %s, 'active',
                    CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                )
                ON CONFLICT (pool_type, dimension, video_filename) DO UPDATE SET
                    reference_score = EXCLUDED.reference_score,
                    prior_mu = EXCLUDED.prior_mu,
                    is_golden = EXCLUDED.is_golden,
                    golden_score = EXCLUDED.golden_score,
                    ingest_batch_id = COALESCE(EXCLUDED.ingest_batch_id, batch_items.ingest_batch_id),
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    item["video_filename"],
                    pool_type,
                    dimension,
                    item.get("reference_score"),
                    item.get("prior_mu", item.get("mu", Config.TRUESKILL_MU)),
                    item.get("is_golden", False),
                    item.get("golden_score"),
                    item.get("mu", Config.TRUESKILL_MU),
                    item.get("sigma", Config.TRUESKILL_SIGMA),
                    item.get("ingest_batch_id"),
                ),
            )

        cur.execute("SELECT COUNT(*) FROM batch_items WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))
        if int(cur.fetchone()[0]) > before:
            cur.execute("UPDATE dimension_run_state SET full_complete=FALSE,budget_complete=FALSE WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))
            cur.execute("UPDATE batch_items SET status='active',is_converged=FALSE WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))

    
    @staticmethod
    def _effective_weight_from_eta(eta):
        return max(0.2, min(1.0, float(eta)))


    def _has_seen_opponent(self, cur, pool_type, dimension, video_filename, opponent_video):
        cur.execute(
            """
            SELECT COUNT(*)
            FROM comparison_results
            WHERE pool_type = %s
              AND dimension = %s
              AND (
                    (video1 = %s AND video2 = %s)
                 OR (video1 = %s AND video2 = %s)
              )
            """,
            (pool_type, dimension, video_filename, opponent_video, opponent_video, video_filename),
        )
        row = cur.fetchone()
        return int(row[0] or 0) > 0


    @staticmethod
    def _seconds_until(next_unlock_at):
        if next_unlock_at is None:
            return max(1, Config.TASK_LOCK_SECONDS)
        remaining_seconds = int(
            (next_unlock_at - datetime.now(next_unlock_at.tzinfo)).total_seconds()
        )
        return max(1, remaining_seconds)

    @staticmethod
    def _fetchone_dict(cur):
        row = cur.fetchone()
        if row is None:
            return None
        columns = [desc[0] for desc in cur.description]
        return dict(zip(columns, row))

    @staticmethod
    def _fetchall_dict(cur):
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in rows]


