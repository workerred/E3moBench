#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Export all annotator confidence by pool/dimension into one JSON file")
    parser.add_argument("--output", default=None, help="Output JSON path, default exports/annotator_dimension_confidence.json")
    return parser.parse_args()


def get_conn():
    import psycopg
    if not Config.DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(Config.DATABASE_URL)


def fetch_rows(conn):
    query = """
        SELECT
            a.annotator_id,
            ads.pool_type,
            ads.dimension,
            ads.eta,
            ads.effective_weight,
            COALESCE((
                SELECT COUNT(*)
                FROM comparison_results cr
                WHERE cr.annotator_id = ads.annotator_id
                  AND cr.pool_type = ads.pool_type
                  AND cr.dimension = ads.dimension
                  AND cr.is_burn_in = FALSE
            ), 0) AS completed_pairs,
            ads.last_nightly_at
        FROM annotator_dimension_stats ads
        JOIN annotators a ON ads.annotator_id = a.id
        ORDER BY a.annotator_id, ads.pool_type, ads.dimension
    """
    with conn.cursor() as cur:
        cur.execute(query)
        cols = [desc[0] for desc in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def build_confidence_document(rows):
    doc = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total_records": len(rows),
        "annotators": {},
    }
    for row in rows:
        annotator_id = row["annotator_id"]
        pool_type = row["pool_type"]
        dimension = row["dimension"]
        doc["annotators"].setdefault(annotator_id, {})
        doc["annotators"][annotator_id].setdefault(pool_type, {})
        doc["annotators"][annotator_id][pool_type][dimension] = {
            "eta": float(row["eta"]),
            "effective_weight": float(row["effective_weight"]),
            "completed_pairs": int(row.get("completed_pairs") or 0),
            "last_nightly_at": row["last_nightly_at"].isoformat() if row.get("last_nightly_at") else None,
        }
    return doc


def main():
    args = parse_args()
    out_path = Path(args.output) if args.output else (Config.EXPORTS_DIR / "annotator_dimension_confidence.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    conn = get_conn()
    try:
        rows = fetch_rows(conn)
    finally:
        conn.close()

    doc = build_confidence_document(rows)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"exported {doc['total_records']} records -> {out_path}")


if __name__ == "__main__":
    main()
