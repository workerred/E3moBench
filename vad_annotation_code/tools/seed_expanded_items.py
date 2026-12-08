import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config
from repositories.annotation_repo import AnnotationRepository
from services.reference_prior_service import ReferencePriorService


def main():
    parser = argparse.ArgumentParser(description="Seed expanded items into batch_items with ingest_batch_id")
    parser.add_argument("--pool-type", choices=["evoked", "expressed"], required=True)
    parser.add_argument("--dimension", choices=Config.DIMENSIONS, required=True)
    parser.add_argument("--ingest-batch-id", default="initial")
    args = parser.parse_args()

    if not Config.DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured, so seed cannot run.")

    try:
        import psycopg
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "psycopg is not installed. Use the project virtual environment or install psycopg first."
        ) from exc

    class _ScriptDatabase:
        def __init__(self, dsn):
            self.dsn = dsn

        def transaction(self):
            class _Tx:
                def __init__(self, dsn):
                    self.dsn = dsn
                    self.conn = None
                    self.cur = None

                def __enter__(self):
                    self.conn = psycopg.connect(self.dsn)
                    self.cur = self.conn.cursor()
                    return self.conn, self.cur

                def __exit__(self, exc_type, exc, tb):
                    try:
                        if self.conn is not None:
                            if exc_type is None:
                                self.conn.commit()
                            else:
                                self.conn.rollback()
                    finally:
                        if self.cur is not None:
                            self.cur.close()
                        if self.conn is not None:
                            self.conn.close()

            return _Tx(self.dsn)

    database = _ScriptDatabase(Config.DATABASE_URL)
    repository = AnnotationRepository(database)
    seed_items = ReferencePriorService.build_seed_items_for_dimension(args.pool_type, args.dimension)

    for item in seed_items:
        item["ingest_batch_id"] = args.ingest_batch_id

    with database.transaction() as (_, cur):
        repository._seed_items(cur, args.pool_type, args.dimension, seed_items)

    print(f"seeded {len(seed_items)} items for {args.pool_type}/{args.dimension} with ingest_batch_id={args.ingest_batch_id}")


if __name__ == "__main__":
    main()
