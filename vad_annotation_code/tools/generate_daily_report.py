"""Export measured database statistics and the latest BPA run for each subtask."""
import json
from datetime import date
from pathlib import Path
from config import Config

def generate_daily_json(report_date=None,db_dsn=None,output_dir=None):
    import psycopg
    day=report_date or date.today()
    output=Path(output_dir or Config.EXPORTS_DIR/"daily_reports")
    output.mkdir(parents=True,exist_ok=True)
    with psycopg.connect(db_dsn or Config.DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT ON (pool_type,dimension) pool_type,dimension,metadata,created_at FROM mle_snapshots ORDER BY pool_type,dimension,created_at DESC,id DESC")
            latest=[{"pool_type":r[0],"dimension":r[1],"metadata":r[2],"created_at":r[3]} for r in cur.fetchall()]
            cur.execute("SELECT pool_type,dimension,COUNT(*) FROM comparison_results WHERE NOT is_burn_in AND created_at::date=%s GROUP BY pool_type,dimension",(day,))
            counts=[{"pool_type":r[0],"dimension":r[1],"comparisons":r[2]} for r in cur.fetchall()]
    path=output/f"daily_report_{day.isoformat()}.json"
    path.write_text(json.dumps({"date":day.isoformat(),"comparisons":counts,"latest_bpa_runs":latest},ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    return path
