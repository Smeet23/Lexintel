"""SQL for matters."""

from uuid import UUID

from lexintel.errors import NotFound

_WITH_QUERY_COUNT = """
    SELECT m.*, (SELECT count(*) FROM matter_queries q WHERE q.matter_id = m.id) AS queries_count
    FROM matters m
"""


def get_matter(conn, matter_id: UUID) -> dict:
    row = conn.execute(_WITH_QUERY_COUNT + " WHERE id = %s", (matter_id,)).fetchone()
    if row is None:
        raise NotFound("Matter not found")
    return row


def lock_matter(conn, matter_id: UUID) -> dict:
    """Return the matter and keep it from being deleted until the transaction ends."""
    row = conn.execute("SELECT * FROM matters WHERE id = %s FOR KEY SHARE", (matter_id,)).fetchone()
    if row is None:
        raise NotFound("Matter not found")
    return row


def list_matters(conn) -> list[dict]:
    return conn.execute(_WITH_QUERY_COUNT + " ORDER BY created_at DESC").fetchall()


def create_matter(conn, name: str) -> dict:
    return conn.execute("INSERT INTO matters (name) VALUES (%s) RETURNING *", (name,)).fetchone()


def cancel_jobs(conn, matter_id: UUID, statuses: list[str]) -> int:
    """Cancel the matter's ingestion jobs that are in one of `statuses`; return how many changed."""
    cursor = conn.execute(
        """
        UPDATE ingestion_jobs j SET status = 'cancelled', lease_token = NULL, lease_until = NULL,
            updated_at = now()
        FROM documents d
        WHERE j.document_id = d.id AND d.matter_id = %s AND j.status = ANY(%s)
        """,
        (matter_id, statuses),
    )
    return cursor.rowcount


def delete_matter(conn, matter_id: UUID) -> list[dict]:
    """Delete the matter and its documents; return the stored file names to remove."""
    if conn.execute("SELECT id FROM matters WHERE id = %s FOR UPDATE", (matter_id,)).fetchone() is None:
        raise NotFound("Matter not found")
    files = conn.execute(
        "DELETE FROM documents WHERE matter_id = %s RETURNING original_path, preview_path", (matter_id,)
    ).fetchall()
    conn.execute("DELETE FROM matters WHERE id = %s", (matter_id,))
    return files
