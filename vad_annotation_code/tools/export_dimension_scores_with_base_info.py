#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config
from services.reference_prior_service import ReferencePriorService


def parse_args():
    parser = argparse.ArgumentParser(description="Export all sample scores/sigmas grouped by dimension with local base info")
    parser.add_argument("--output-dir", default=None, help="Output directory, default exports/dimensions")
    return parser.parse_args()


def get_conn():
    import psycopg
    if not Config.DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(Config.DATABASE_URL)


def load_local_base_items(pool_type):
    return ReferencePriorService.load_metadata_records(pool_type)


def build_base_info_map(items):
    mapping = {}
    for item in items:
        video_name = item.get("video") or item.get("sample_video_name")
        if video_name:
            mapping[str(video_name)] = item
    return mapping


def merge_base_with_score(base, row):
    merged = dict(base)
    merged.update(
        {
            "video_filename": row["video_filename"],
            "pool_type": row["pool_type"],
            "dimension": row["dimension"],
            "score_prior_mu": row["prior_mu"],
            "score_mu": row.get("offline_mu"),
            "score_source": "offline_bpa" if row.get("offline_mu") is not None else "not_estimated",
            "score_mode": row.get("score_mode"),
            "score_sigma": row.get("offline_sigma"),
            "comparison_count": row["comparison_count"],
            "unique_opponent_count": row["unique_opponent_count"],
            "is_golden": row["is_golden"],
            "golden_score": row["golden_score"],
            "is_budget_ready": row["is_budget_ready"],
            "is_full_ready": row["is_full_ready"],
            "is_stalled": row["is_stalled"],
            "is_converged": row["is_converged"],
            "ingest_batch_id": row.get("ingest_batch_id"),
        }
    )
    return merged


def fetch_scores(conn):
    query = """
        SELECT
            video_filename,
            pool_type,
            dimension,
            prior_mu,
            mu,
            sigma,
            offline_mu,
            offline_sigma,
            comparison_count,
            COALESCE(unique_opponent_count, 0) AS unique_opponent_count,
            is_golden,
            golden_score,
            COALESCE(is_budget_ready, FALSE) AS is_budget_ready,
            COALESCE(is_full_ready, FALSE) AS is_full_ready,
            COALESCE(is_stalled, FALSE) AS is_stalled,
            is_converged,
            ingest_batch_id
        FROM batch_items
        ORDER BY pool_type, dimension, video_filename
    """
    with conn.cursor() as cur:
        cur.execute(query)
        cols = [desc[0] for desc in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def main():
    args = parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else (Config.EXPORTS_DIR / "dimensions")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_maps = {
        "evoked": build_base_info_map(load_local_base_items("evoked")),
        "expressed": build_base_info_map(load_local_base_items("expressed")),
    }

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        rows = fetch_scores(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT ON (pool_type,dimension) pool_type,dimension,metadata FROM mle_snapshots ORDER BY pool_type,dimension,created_at DESC,id DESC")
            run_metadata = {f"{r[0]}_{r[1]}":r[2] for r in cur.fetchall()}
    finally:
        conn.close()

    grouped = {}
    for row in rows:
        pool_type = row["pool_type"]
        dimension = row["dimension"]
        row["score_mode"] = (run_metadata.get(f"{pool_type}_{dimension}") or {}).get("mode")
        base = base_maps.get(pool_type, {}).get(row["video_filename"], {"video": row["video_filename"]})
        item = merge_base_with_score(base, row)
        grouped.setdefault(dimension, []).append(item)

    exported_at = datetime.now(timezone.utc).isoformat()
    for dimension, items in grouped.items():
        out_path = out_dir / f"{dimension}.json"
        payload = {
            "dimension": dimension,
            "exported_at": exported_at,
            "total_items": len(items),
            "run_metadata": {k:v for k,v in run_metadata.items() if k.endswith("_"+dimension)},
            "items": items,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"exported {dimension}: {len(items)} -> {out_path}")


if __name__ == "__main__":
    main()
