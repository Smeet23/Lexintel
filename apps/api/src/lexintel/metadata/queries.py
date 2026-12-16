"""SQL for stored artifacts: save corrections and model results.

Changed passages need no extra step: a trigger refreshes the search passages and the ranking service
embeds the new ones locally.
"""

from uuid import UUID

from lexintel.documents.queries import split_artifact

ACTIVE_JOBS = ["queued", "parsing", "retrying", "extract_queued", "extracting"]


def save_artifact(conn, document_id: UUID, artifact: dict) -> None:
    conn.execute(
        "UPDATE parsed_documents SET artifact = %s, source = %s WHERE document_id = %s",
        (*split_artifact(artifact), document_id),
    )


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
