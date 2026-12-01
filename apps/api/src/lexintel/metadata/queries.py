"""SQL for stored artifacts: save corrections and model results, and requeue indexing when passages change."""

from uuid import UUID

from psycopg.types.json import Jsonb

ACTIVE_JOBS = ["queued", "parsing", "indexing", "retrying"]


def save_artifact(conn, document_id: UUID, artifact: dict) -> None:
    conn.execute("UPDATE parsed_documents SET artifact = %s WHERE document_id = %s", (Jsonb(artifact), document_id))


def requeue_for_index(conn, document_id: UUID, *, skip_active: bool = False) -> None:
    """Drop the published vectors and queue the job so the worker indexes the new passages.

    `skip_active` leaves a job alone while a worker may still be processing it (used by the backfill).
    """
    conn.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))
    conn.execute(
        """
        UPDATE ingestion_jobs SET status = 'queued', attempts = 0, available_at = now(), lease_token = NULL,
            lease_until = NULL, error_code = NULL, error_detail = NULL, updated_at = now()
        WHERE document_id = %s
        """
        + (" AND status <> ALL(%s)" if skip_active else ""),
        (document_id, ACTIVE_JOBS) if skip_active else (document_id,),
    )


def store(conn, document_id: UUID, artifact: dict, *, chunks_changed: bool) -> None:
    save_artifact(conn, document_id, artifact)
    if chunks_changed:
        # New sections and passages: drop published vectors and let the worker index again.
        requeue_for_index(conn, document_id)


def mark_extraction_partial(conn, document_id: UUID) -> None:
    """Record that a running background extraction stopped without finishing."""
    conn.execute(
        """UPDATE parsed_documents SET artifact = jsonb_set(artifact, '{profile,extraction,status}', '"partial"')
           WHERE document_id = %s AND artifact #>> '{profile,extraction,status}' = 'running'""",
        (document_id,),
    )


def parsed_documents_at_rest(conn, matter_id: str | None = None) -> list[dict]:
    """Parsed documents whose job is not active (those are left to the worker), optionally in one matter."""
    query = """SELECT p.document_id, d.name FROM parsed_documents p JOIN documents d ON d.id = p.document_id
               JOIN ingestion_jobs j ON j.document_id = d.id
               WHERE j.status <> ALL(%s)"""
    if matter_id:
        return conn.execute(query + " AND d.matter_id = %s", (ACTIVE_JOBS, matter_id)).fetchall()
    return conn.execute(query, (ACTIVE_JOBS,)).fetchall()
