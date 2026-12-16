"""Apply the numbered SQL files in lexintel/db/migrations in order, each exactly once.

    python -m lexintel.db.migrate        (pnpm db:migrate)

Add a migration by creating the next numbered file; never edit one that has been applied.
"""

import logging
from pathlib import Path

import psycopg
from psycopg import sql

from lexintel.config import get_settings

MIGRATIONS = Path(__file__).with_name("migrations")
LOCK_ID = 7_419_001  # serializes concurrent runs, e.g. several services starting together
logger = logging.getLogger(__name__)


def migration_files() -> list[Path]:
    return sorted(MIGRATIONS.glob("*.sql"))


def migrate(dsn: str | None = None, *, schema: str | None = None) -> list[str]:
    """Apply pending migrations and return their versions. `schema` targets a separate schema (tests)."""
    applied: list[str] = []
    with psycopg.connect(dsn or get_settings().database_url, autocommit=True) as conn:
        if schema:
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
            conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_ID,))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
            for path in migration_files():
                if path.stem in done:
                    continue
                with conn.transaction():
                    conn.execute(path.read_text())
                    conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
                applied.append(path.stem)
                logger.info("Applied %s", path.stem)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))
    return applied


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    applied = migrate()
    print(f"{len(applied)} migration(s) applied" if applied else "Database is up to date")


if __name__ == "__main__":
    main()
