# Database credentials are loaded from the private .env configuration.
"""Database helpers."""

from contextlib import contextmanager

from config import Config


class Database:
    """Lazy PostgreSQL connector with optional pooling."""

    def __init__(self, dsn=None):
        self.dsn = dsn or Config.DATABASE_URL
        self._pool = None
        self._pool_checked = False

    def is_configured(self):
        return bool(self.dsn)

    def connect(self):
        if not self.dsn:
            raise RuntimeError("DATABASE_URL is not configured.")
        psycopg = self._load_psycopg()
        return psycopg.connect(self.dsn)

    @contextmanager
    def transaction(self):
        if not self.dsn:
            raise RuntimeError("DATABASE_URL is not configured.")

        pool = self._get_pool()
        if pool is not None:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    yield conn, cur
            return

        conn = self.connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    yield conn, cur
        finally:
            conn.close()

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool = None
            self._pool_checked = False

    def _load_psycopg(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for PostgreSQL access. Install psycopg[binary]."
            ) from exc
        return psycopg

    def _get_pool(self):
        if self._pool_checked:
            return self._pool

        self._pool_checked = True
        if not self.dsn:
            return None

        try:
            from psycopg_pool import ConnectionPool
        except ImportError:
            self._pool = None
            return None

        self._pool = ConnectionPool(
            conninfo=self.dsn,
            min_size=max(1, Config.DB_MIN_POOL_SIZE),
            max_size=max(1, Config.DB_MAX_POOL_SIZE),
            timeout=max(1, Config.DB_POOL_TIMEOUT_SECONDS),
            open=True,
        )
        return self._pool
