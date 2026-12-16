"""SQL for documents, their ingestion jobs and their parsed passages."""

from uuid import UUID

from psycopg.types.json import Jsonb

from lexintel.errors import NotFound

# Page text with a box per character, layout blocks and tables: about 30 times the size of the text.
# They live in their own column so the queries that read profile, chunks or warnings never load them.
SOURCE_KEYS = ("pages", "layout_blocks", "tables")

DOCUMENT_SELECT = """
    SELECT d.*, j.id AS task_id, j.status AS ingestion_status, j.attempts,
           j.error_code, j.error_detail, j.updated_at, j.available_at,
           p.artifact #>> '{profile,type}' AS document_type,
           p.artifact #>> '{profile,metadata,jurisdiction,value}' AS jurisdiction,
           p.artifact #>> '{profile,subtype}' AS document_subtype,
           p.artifact #>> '{profile,metadata,title,value}' AS document_title,
           CASE WHEN p.artifact #>> '{profile,metadata,document_date,status}' = 'found'
                THEN p.artifact #>> '{profile,metadata,document_date,value}' END AS document_date,
           p.artifact #>> '{profile,extraction,status}' AS extraction_status,
           p.artifact #>> '{profile,classification,method}' AS classification_method,
           COALESCE(p.artifact -> 'warnings', '[]'::jsonb) AS warnings,
           COALESCE(jsonb_array_length(p.artifact -> 'chunks'), 0) AS chunk_count
    FROM documents d
    JOIN ingestion_jobs j ON j.document_id = d.id
    LEFT JOIN parsed_documents p ON p.document_id = d.id
"""


def list_documents(
    conn,
    matter_id: UUID,
    *,
    types: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    party: str | None = None,
) -> list[dict]:
    """The matter's documents in upload order, optionally filtered by type, document date (YYYY-MM-DD) and party."""
    conditions, params = ["d.matter_id = %s"], [matter_id]
    if types:
        conditions.append("p.artifact #>> '{profile,type}' = ANY(%s)")
        params.append(types)
    for bound, operator in ((date_from, ">="), (date_to, "<=")):
        if bound:
            conditions.append(
                f"p.artifact #>> '{{profile,metadata,document_date,status}}' = 'found' "
                f"AND p.artifact #>> '{{profile,metadata,document_date,value}}' {operator} %s"
            )
            params.append(bound)
    if party:
        conditions.append("p.artifact #>> '{profile,metadata,parties,value}' ILIKE %s")
        params.append("%" + party.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    return conn.execute(
        DOCUMENT_SELECT + " WHERE " + " AND ".join(conditions) + " ORDER BY d.created_at, d.id", params
    ).fetchall()


def get_document(conn, matter_id: UUID, document_id: UUID) -> dict:
    row = conn.execute(DOCUMENT_SELECT + " WHERE d.matter_id = %s AND d.id = %s", (matter_id, document_id)).fetchone()
    if row is None:
        raise NotFound("Document not found")
    return row


def insert_document(conn, document_id: UUID, matter_id: UUID, name: str, kind: str, digest: str, path: str) -> bool:
    """Insert the document; False when the matter already holds a file with the same digest."""
    row = conn.execute(
        """
        INSERT INTO documents (id, matter_id, name, file_type, sha256, original_path)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (matter_id, sha256) DO NOTHING RETURNING id
        """,
        (document_id, matter_id, name, kind, digest, path),
    ).fetchone()
    return row is not None


def find_by_digest(conn, matter_id: UUID, digest: str) -> UUID:
    return conn.execute(
        "SELECT id FROM documents WHERE matter_id = %s AND sha256 = %s", (matter_id, digest)
    ).fetchone()["id"]


def queue_ingestion(conn, document_id: UUID) -> None:
    conn.execute("INSERT INTO ingestion_jobs (document_id) VALUES (%s)", (document_id,))


def retry_ingestion(conn, document_id: UUID) -> bool:
    """Queue a failed or cancelled job again; False when the job is not in one of those states."""
    row = conn.execute(
        """
        UPDATE ingestion_jobs SET status = 'queued', attempts = 0, available_at = now(),
            error_code = NULL, error_detail = NULL, updated_at = now()
        WHERE document_id = %s AND status IN ('failed', 'cancelled')
        RETURNING id
        """,
        (document_id,),
    ).fetchone()
    return row is not None


def delete_document(conn, matter_id: UUID, document_id: UUID) -> dict:
    """Delete the document; return its stored file names to remove."""
    row = conn.execute(
        """
        DELETE FROM documents WHERE id = %s AND matter_id = %s
        RETURNING original_path, preview_path
        """,
        (document_id, matter_id),
    ).fetchone()
    if row is None:
        raise NotFound("Document not found")
    return row


def split_artifact(artifact: dict) -> tuple[Jsonb, Jsonb]:
    """The (artifact, source) column values for a whole artifact."""
    light = {key: value for key, value in artifact.items() if key not in SOURCE_KEYS}
    source = {key: artifact[key] for key in SOURCE_KEYS if key in artifact}
    return Jsonb(light), Jsonb(source)


def get_artifact(conn, document_id: UUID, *, lock: bool = False) -> dict | None:
    """The whole parsed artifact, or None before parsing finishes. `lock` holds it for an update."""
    row = conn.execute(
        "SELECT artifact, source FROM parsed_documents WHERE document_id = %s" + (" FOR UPDATE" if lock else ""),
        (document_id,),
    ).fetchone()
    return None if row is None else row["artifact"] | row["source"]


def agreement_candidates(conn, matter_id: UUID) -> list[dict]:
    """Every parsed agreement in the matter, with its metadata and sections, for linking amendments."""
    return conn.execute(
        """
        SELECT d.id, p.artifact #> '{profile,metadata}' AS metadata, p.artifact -> 'sections' AS sections
        FROM documents d JOIN parsed_documents p ON p.document_id = d.id
        WHERE d.matter_id = %s AND p.artifact #>> '{profile,type}' = 'agreement'
        """,
        (matter_id,),
    ).fetchall()


def list_chunks(conn, matter_id: UUID, document_id: UUID | None = None) -> list[dict]:
    """Parsed passages in reading order."""
    condition = " AND d.id = %s" if document_id else ""
    params = (matter_id, document_id) if document_id else (matter_id,)
    return conn.execute(
        """
        SELECT d.id::text || ':' || (entry.ordinal - 1)::text AS id,
               entry.chunk ->> 'content' AS content, entry.chunk -> 'source_spans' AS source_spans,
               entry.chunk ->> 'kind' AS section_type,
               COALESCE(entry.chunk ->> 'section_name', '') AS section_name,
               (entry.ordinal - 1) AS chunk_sequence
        FROM documents d
        JOIN parsed_documents p ON p.document_id = d.id
        CROSS JOIN LATERAL jsonb_array_elements(p.artifact -> 'chunks') WITH ORDINALITY AS entry(chunk, ordinal)
        WHERE d.matter_id = %s
        """
        + condition
        + " ORDER BY d.created_at, d.id, entry.ordinal",
        params,
    ).fetchall()
