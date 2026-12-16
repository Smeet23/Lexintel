from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from lexintel.config import get_settings


@contextmanager
def connection():
    with psycopg.connect(get_settings().database_url, row_factory=dict_row, connect_timeout=5) as conn:
        yield conn


def ping() -> None:
    """Raise unless the database is reachable and the schema is in place."""
    with connection() as conn:
        conn.execute("SELECT 1 FROM ingestion_jobs LIMIT 0")
