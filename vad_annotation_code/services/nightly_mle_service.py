# Core optimizer: runs nightly MLE updates and supports a final weak-prior mode for end-of-study scoring.
"""PostgreSQL orchestration and snapshot utilities for human BPA."""

import json
import logging
from datetime import datetime, timedelta, timezone

import numpy as np

from config import Config

logger = logging.getLogger(__name__)


from services.bpa_optimizer import NightlyMLEOptimizer, candidate_convergence, resolve_prior_settings
from services.comparison_graph import analyze_graph


def _get_db_connection(db_dsn):
    """Open the configured PostgreSQL connection; no credentials are embedded in source."""
    try:
        import psycopg
    except ImportError:
        logger.error("psycopg is not installed")
        raise
    if not db_dsn:
        raise ValueError("DATABASE_URL is not configured")
    return psycopg.connect(db_dsn)


def _ensure_mle_snapshots_table(conn):
    """Ensure snapshot storage exists for a writable fit; never called by dry-run."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS mle_snapshots (
                id SERIAL PRIMARY KEY,
                pool_type VARCHAR(32) NOT NULL
                    CHECK (pool_type IN ('evoked', 'expressed')),
                dimension VARCHAR(32) NOT NULL
                    CHECK (dimension IN ('valence', 'arousal', 'dominance')),
                snapshot_data JSONB NOT NULL,
                metadata JSONB DEFAULT '{}',
                delta_mu DOUBLE PRECISION,
                roi DOUBLE PRECISION,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_mle_snapshots_pool_dim
            ON mle_snapshots(pool_type, dimension, created_at DESC)
            """
        )


def _check_new_annotations(conn, lookback_hours=24):
    """Legacy lookback count helper; active fitting uses per-subtask snapshot watermarks."""
    with conn.cursor() as cur:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        cur.execute(
            "SELECT COUNT(*) FROM comparison_results WHERE created_at >= %s AND is_burn_in = FALSE",
            (cutoff,),
        )
        return cur.fetchone()[0]


def _seed_dimension_items(conn, pool_type, dimension):
    from services.reference_prior_service import ReferencePriorService

    try:
        seed_items = ReferencePriorService.build_seed_items_for_dimension(pool_type, dimension)
    except Exception:
        return 0

    inserted = 0
    with conn.cursor() as cur:
        for item in seed_items:
            cur.execute(
                """
                INSERT INTO batch_items (
                    video_filename, pool_type, dimension,
                    reference_score, prior_mu, is_golden, golden_score,
                    mu, sigma, comparison_count, unique_opponent_count,
                    is_converged, is_budget_ready, is_full_ready, is_stalled, status,
                    created_at, updated_at
                )
                VALUES (
                    %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, 0, 0,
                    FALSE, FALSE, FALSE, FALSE, 'active',
                    CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                )
                ON CONFLICT (pool_type, dimension, video_filename) DO NOTHING
                """,
                (
                    item['video_filename'],
                    pool_type,
                    dimension,
                    item.get('reference_score'),
                    item.get('prior_mu', item.get('mu', Config.TRUESKILL_MU)),
                    item.get('is_golden', False),
                    item.get('golden_score'),
                    item.get('mu', Config.TRUESKILL_MU),
                    item.get('sigma', Config.TRUESKILL_SIGMA),
                ),
            )
            inserted += cur.rowcount or 0
    if inserted:
        with conn.cursor() as cur:
            cur.execute("UPDATE dimension_run_state SET full_complete=FALSE,budget_complete=FALSE WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))
            cur.execute("UPDATE batch_items SET status='active',is_converged=FALSE WHERE pool_type=%s AND dimension=%s",(pool_type,dimension))
    return inserted


def _ensure_all_known_dimensions_seeded(conn, logger=None):
    count = 0
    for pool_type in Config.POOL_TYPES:
        for dimension in Config.DIMENSIONS:
            count += _seed_dimension_items(conn, pool_type, dimension)
    if logger is not None and count > 0:
        logger.info('????? batch_items %d ??', count)
    return count


def _load_all_comparisons(conn):
    """Load non-practice responses and encode A/similar/B as 0/1/2.
    
    Annotator identifiers come from private database study IDs; do not publish
    raw participant mappings or database dumps with the source release."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                cr.id,
                cr.pool_type,
                cr.dimension,
                a.annotator_id AS annotator,
                cr.video1 AS sample_a,
                cr.video2 AS sample_b,
                CASE cr.result
                    WHEN 'video1_greater' THEN 0
                    WHEN 'draw' THEN 1
                    WHEN 'video2_greater' THEN 2
                END AS result,
                cr.weight
            FROM comparison_results cr
            JOIN annotators a ON cr.annotator_id = a.id
            WHERE cr.is_burn_in = FALSE
            ORDER BY cr.created_at
            """
        )
        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def _load_dimension_items(conn, pool_type, dimension):
    """Load and lock all imported states in deterministic order before offline fitting.
    
    This includes unseen and completed samples. Keeping both online and
    offline columns prevents temporary scheduling updates from affecting
    uncertainty smoothing or exported VAD targets."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                video_filename, mu, sigma, comparison_count,
                is_converged, is_golden, golden_score, prior_mu, status, offline_sigma, offline_mu
            FROM batch_items
            WHERE pool_type = %s AND dimension = %s
            ORDER BY video_filename FOR UPDATE
            """,
            (pool_type, dimension),
        )
        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def _get_active_dimensions(conn):
    # Include completed pools so --force/--final can re-estimate them.
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT pool_type, dimension FROM batch_items ORDER BY pool_type, dimension")
        return [{"pool_type":x[0],"dimension":x[1]} for x in cur.fetchall()]


def _get_previous_mu(conn, pool_type, dimension):
    """Legacy helper for reading current stored means; not an offline stopping test."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT snapshot_data
            FROM mle_snapshots
            WHERE pool_type = %s AND dimension = %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (pool_type, dimension),
        )
        row = cur.fetchone()
        if row is None:
            return None
        raw = row[0]
        snapshot = raw if isinstance(raw, dict) else json.loads(raw)
        return np.array(snapshot.get("mu_values", []), dtype=np.float64)


def _save_mle_snapshot(conn, pool_type, dimension, scores, sigmas, sample_ids, metadata):
    """Persist aligned sample IDs/scores/sigmas with the exact settings and diagnostics."""
    with conn.cursor() as cur:
        snapshot_data = json.dumps({
            "sample_ids": sample_ids,
            "mu_values": scores.tolist() if hasattr(scores, 'tolist') else list(scores),
            "sigma_values": sigmas.tolist() if hasattr(sigmas, 'tolist') else list(sigmas),
        })
        cur.execute(
            """
            INSERT INTO mle_snapshots (pool_type, dimension, snapshot_data, metadata, created_at)
            VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP)
            """,
            (pool_type, dimension, snapshot_data, json.dumps(metadata)),
        )


def _json_safe_metadata(value):
    if isinstance(value, dict):
        return {key: _json_safe_metadata(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe_metadata(item) for item in value]
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    return value


def _get_previous_snapshot(conn, pool_type, dimension):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT snapshot_data
            FROM mle_snapshots
            WHERE pool_type = %s AND dimension = %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (pool_type, dimension),
        )
        row = cur.fetchone()
        if row is None:
            return None
        raw = row[0]
        snapshot = raw if isinstance(raw, dict) else json.loads(raw)
        return {
            "sample_ids": snapshot.get("sample_ids", []),
            "mu_values": snapshot.get("mu_values", []),
        }


def _compute_delta_mu_with_fallback(current_scores, sample_ids, previous_snapshot, current_items_map):
    if previous_snapshot:
        prev_ids = previous_snapshot.get("sample_ids", []) or []
        prev_mu_values = previous_snapshot.get("mu_values", []) or []
        if prev_ids and len(prev_ids) == len(prev_mu_values):
            prev_map = dict(zip(prev_ids, prev_mu_values))
            current_map = dict(zip(sample_ids, current_scores))
            common_ids = [sample_id for sample_id in sample_ids if sample_id in prev_map]
            if common_ids:
                deltas = [abs(float(current_map[sample_id]) - float(prev_map[sample_id])) for sample_id in common_ids]
                return float(np.mean(deltas))

    baseline = []
    current = []
    for index, sample_id in enumerate(sample_ids):
        item = current_items_map.get(sample_id, {})
        baseline.append(float(item.get("mu", Config.TRUESKILL_MU)))
        current.append(float(current_scores[index]))
    if not baseline:
        return 0.0
    return float(np.mean(np.abs(np.array(current) - np.array(baseline))))


def _compute_run_top_changes(items_map, sample_ids, new_scores, new_sigmas, top_n=30):
    """Summarize largest score/sigma changes for administrative diagnosis."""
    changes = []
    for index, sample_id in enumerate(sample_ids):
        item = items_map.get(sample_id, {})
        mu_before = float(item.get("mu", Config.TRUESKILL_MU))
        sigma_before = float(item.get("sigma", Config.TRUESKILL_SIGMA))
        mu_after = float(new_scores[index])
        sigma_after = float(new_sigmas[index])
        mu_delta = round(mu_after - mu_before, 4)
        sigma_delta = round(sigma_after - sigma_before, 4)
        changes.append({
            "video_filename": sample_id,
            "mu_before": round(mu_before, 4),
            "mu_after": round(mu_after, 4),
            "mu_delta": mu_delta,
            "sigma_before": round(sigma_before, 4),
            "sigma_after": round(sigma_after, 4),
            "sigma_delta": sigma_delta,
            "comparison_count": int(item.get("comparison_count", 0)),
            "direction": "up" if mu_delta > 0 else ("down" if mu_delta < 0 else "unchanged"),
        })
    changes.sort(key=lambda change: (abs(change["mu_delta"]), abs(change["sigma_delta"])), reverse=True)
    return changes[:top_n]


def _get_last_mle_timestamp(conn, pool_type, dimension):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT MAX(created_at)
            FROM mle_snapshots
            WHERE pool_type = %s AND dimension = %s
            """,
            (pool_type, dimension),
        )
        row = cur.fetchone()
        return row[0] if row and row[0] is not None else None


def _get_new_annotation_count_since_last_mle(conn, pool_type, dimension):
    last_mle_at = _get_last_mle_timestamp(conn, pool_type, dimension)
    with conn.cursor() as cur:
        if last_mle_at is None:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM comparison_results
                WHERE pool_type = %s AND dimension = %s AND is_burn_in = FALSE
                """,
                (pool_type, dimension),
            )
        else:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM comparison_results
                WHERE pool_type = %s AND dimension = %s AND is_burn_in = FALSE
                  AND created_at > %s
                """,
                (pool_type, dimension, last_mle_at),
            )
        return int(cur.fetchone()[0] or 0)


def _check_three_night_convergence(conn, pool_type, dimension, delta_mu_threshold):
    """Legacy score-stability diagnostic retained for compatibility, not used for completion."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT delta_mu
            FROM mle_snapshots
            WHERE pool_type = %s AND dimension = %s
            ORDER BY created_at DESC
            LIMIT 3
            """,
            (pool_type, dimension),
        )
        recent = [row[0] for row in cur.fetchall() if row[0] is not None]
        if len(recent) < 3:
            return False
        return all(dm is not None and dm < delta_mu_threshold for dm in recent)


def _update_batch_items(conn, pool_type, dimension, result, sample_ids, items, complete, graph):
    """Persist aligned offline estimates and mirror them into provisional scheduling state.
    
    Only global candidate-mean completion changes a subtask to completed.
    Anchor references stay assignable during normal annotation and are
    excluded from that mean. Coverage counts come from valid comparisons."""
    with conn.cursor() as cur:
        for i,sid in enumerate(sample_ids):
            item = items[sid]
            gold = bool(item.get("is_golden"))
            score = float(result["scores"][i])
            sigma = float(result["sigmas"][i])
            cur.execute("""
                UPDATE batch_items SET mu=%s, sigma=%s, offline_mu=%s, offline_sigma=%s,
                    is_converged=%s, is_full_ready=%s, is_budget_ready=FALSE, is_stalled=FALSE,
                    comparison_count=%s, unique_opponent_count=%s, status=%s, updated_at=CURRENT_TIMESTAMP
                WHERE pool_type=%s AND dimension=%s AND video_filename=%s
                """, (score,sigma,score,sigma,complete and not gold,complete and not gold,
                      graph["comparison_counts"][sid],graph["unique_opponent_counts"][sid],
                      "completed" if complete and not gold else "active",pool_type,dimension,sid))


def run_mle_for_all_dimensions(db_dsn,max_epochs=2000,patience=50,delta_mu_threshold=0.05,
        fisher_sigma_threshold=None,roi_warning_threshold=0.001,lookback_hours=24,
        skip_if_no_new=True,dry_run=False,logger=None,min_new_comparisons=None,force=False,
        target_pool_type=None,target_dimension=None,final_mode=False,
        prior_l2_weight=None,prior_decay=None):
    """Fit all imported items in each eligible pool; dry_run makes no database writes.

    delta_mu_threshold, ROI and connectivity are diagnostics, never alternative stopping rules.
    """
    logger = logger or logging.getLogger("nightly_mle")
    # Resolve runtime controls once and persist the effective settings with the fit.
    threshold = Config.FISHER_SIGMA_THRESHOLD if fisher_sigma_threshold is None else fisher_sigma_threshold
    minimum = Config.MIN_NEW_COMPARISONS if min_new_comparisons is None else min_new_comparisons
    if threshold <= 0 or minimum < 0:
        raise ValueError("Invalid stopping threshold or trigger count")
    if target_pool_type and not Config.validate_pool_type(target_pool_type):
        raise ValueError("Invalid pool type")
    if target_dimension and not Config.validate_dimension(target_dimension):
        raise ValueError("Invalid dimension")
    lam,gamma = resolve_prior_settings(final_mode,prior_l2_weight,prior_decay)
    mode = "final_weak_prior" if final_mode else "paper_default"
    if not final_mode and (lam != 1. or gamma != .01):
        mode = "custom_prior"
    summary = {"dimensions_processed":0,"errors":[],"skipped":False,"mode":mode,"runs":[]}
    conn = _get_db_connection(db_dsn)
    conn.autocommit = False
    try:
        if not dry_run:
            _ensure_mle_snapshots_table(conn)
            _ensure_all_known_dimensions_seeded(conn,logger)
            conn.commit()
        dimensions = [x for x in _get_active_dimensions(conn)
                      if (not target_pool_type or x["pool_type"]==target_pool_type)
                      and (not target_dimension or x["dimension"]==target_dimension)]
        for dim in dimensions:
            pool,dimension = dim["pool_type"],dim["dimension"]
            try:
                new_count = _get_new_annotation_count_since_last_mle(conn,pool,dimension)
                if not force and skip_if_no_new and new_count < minimum:
                    continue
                # Lock the sample state before reading comparisons so online submissions
                # cannot be overwritten by an offline fit based on an older data snapshot.
                items = _load_dimension_items(conn,pool,dimension)
                rows = [x for x in _load_all_comparisons(conn) if x["pool_type"]==pool and x["dimension"]==dimension]
                if not rows:
                    conn.rollback()
                    continue
                new_count = _get_new_annotation_count_since_last_mle(conn,pool,dimension)
                if not force and skip_if_no_new and new_count < minimum:
                    conn.rollback()
                    continue
                item_map = {x["video_filename"]:x for x in items}
                # Include isolated, never-compared imported samples.
                # Unseen samples must remain in the offline uncertainty mean.
                sample_ids = sorted(item_map)
                unknown = {c[k] for c in rows for k in ("sample_a","sample_b")} - set(sample_ids)
                if unknown:
                    raise ValueError(f"Comparisons refer to unimported videos: {sorted(unknown)}")
                gold = [bool(item_map[s].get("is_golden")) for s in sample_ids]
                priors = [float(item_map[s]["golden_score"] if g else item_map[s]["prior_mu"]) for s,g in zip(sample_ids,gold)]
                # Dedicated offline columns survive temporary online TrueSkill updates.
                previous_sigma = [float(item_map[s].get("offline_sigma") or Config.TRUESKILL_SIGMA) for s in sample_ids]
                optimizer = NightlyMLEOptimizer(max_epochs=max_epochs,patience=patience,lam_anchor=lam,gamma_decay=gamma)
                result = optimizer.optimize(rows,sample_ids,priors,golden_mask=gold,
                    weights=[float(x.get("weight",1)) for x in rows],previous_sigmas=previous_sigma)
                # Connectivity/coverage diagnose sampling; only mean candidate
                # uncertainty below decides annotation completion.
                graph = analyze_graph(rows,sample_ids,[s for s,g in zip(sample_ids,gold) if g])
                stopping = candidate_convergence(result["sigmas"],gold,threshold)
                previous = _get_previous_snapshot(conn,pool,dimension)
                delta_mu = _compute_delta_mu_with_fallback(result["scores"],sample_ids,previous,item_map)
                roi = optimizer.compute_roi(previous_sigma,result["sigmas"],new_count)
                metadata = _json_safe_metadata({
                    "mode":mode,"settings":result["settings"],"tie_margin":result["tie_margin"],
                    "termination_reason":result["termination_reason"],"optimizer_converged":result["converged"],
                    "stopping":stopping,"graph":graph,"delta_mu":delta_mu,"roi":roi,
                    "epochs":result["epochs"],"final_loss":result["final_loss"],
                    "min_comparisons":graph["min_comparisons"],"day_comparison_count":new_count,
                    "new_comparisons_since_last_mle":new_count,
                    "annotator_reliability":result["annotator_reliability"],
                    "top_changes":_compute_run_top_changes(item_map,sample_ids,result["scores"],result["sigmas"],top_n=30)})
                if not dry_run:
                    _update_batch_items(conn,pool,dimension,result,sample_ids,item_map,stopping["complete"],graph)
                    _save_mle_snapshot(conn,pool,dimension,result["scores"],result["sigmas"],sample_ids,metadata)
                    with conn.cursor() as cur:
                        cur.execute("""UPDATE mle_snapshots SET delta_mu=%s,roi=%s WHERE id=(
                            SELECT id FROM mle_snapshots WHERE pool_type=%s AND dimension=%s ORDER BY created_at DESC,id DESC LIMIT 1)""",
                            (delta_mu if np.isfinite(delta_mu) else None,roi,pool,dimension))
                        for rater,eta in result["annotator_reliability"].items():
                            cur.execute("""INSERT INTO annotator_dimension_stats
                                (annotator_id,pool_type,dimension,eta,effective_weight,last_nightly_at)
                                SELECT id,%s,%s,%s,%s,CURRENT_TIMESTAMP FROM annotators WHERE annotator_id=%s
                                ON CONFLICT (annotator_id,pool_type,dimension) DO UPDATE SET
                                eta=EXCLUDED.eta,effective_weight=EXCLUDED.effective_weight,last_nightly_at=CURRENT_TIMESTAMP""",
                                (pool,dimension,eta,eta,rater))
                        cur.execute("""INSERT INTO dimension_run_state
                            (pool_type,dimension,budget_complete,full_complete,stalled_tail_count,updated_at)
                            VALUES (%s,%s,FALSE,%s,0,CURRENT_TIMESTAMP)
                            ON CONFLICT (pool_type,dimension) DO UPDATE SET budget_complete=FALSE,
                            full_complete=EXCLUDED.full_complete,stalled_tail_count=0,updated_at=CURRENT_TIMESTAMP""",
                            (pool,dimension,stopping["complete"]))
                    conn.commit()
                if dry_run:
                    conn.rollback()
                summary["runs"].append({"pool_type":pool,"dimension":dimension,**metadata})
                summary["dimensions_processed"] += 1
                logger.info("%s/%s mode=%s candidate_mean_sigma=%s complete=%s components=%s delta=%.4f",
                    pool,dimension,mode,stopping["mean_candidate_sigma"],stopping["complete"],graph["component_count"],result["tie_margin"])
                if not graph["is_connected"]:
                    logger.warning("Comparison graph has %d components; %d candidates lack an anchor path",
                        graph["component_count"],len(graph["candidates_without_anchor_path"]))
            except Exception as exc:
                conn.rollback()
                logger.exception("Failed %s/%s",pool,dimension)
                summary["errors"].append({"pool_type":pool,"dimension":dimension,"error":str(exc)})
        summary["skipped"] = summary["dimensions_processed"]==0 and not summary["errors"]
        if dry_run:
            conn.rollback()
    finally:
        conn.close()
    return summary
