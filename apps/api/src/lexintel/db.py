from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from lexintel.config import settings


@contextmanager
def connection():
    with psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=5) as conn:
        yield conn
