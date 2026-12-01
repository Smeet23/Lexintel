"""SQL for ingestion jobs: claim with a lease, renew it, check it, and move the job between statuses."""

from dataclasses import dataclass
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from lexintel.config import get_settings
from lexintel.db import connection


class LeaseLost(Exception):
    pass


@dataclass(frozen=True)
class Job:
    id: UUID
    document_id: UUID
    token: UUID
    attempts: int
    name: str
    file_type: str
    original_path: str
    sha256: str


def claim_job() -> Job | None:
    token, settings = uuid4(), get_settings()
    with connection() as conn:
        conn.execute(
            """
            UPDATE ingestion_jobs SET status = 'failed', lease_token = NULL, lease_until = NULL,
                error_code = 'attempts_exhausted', error_detail = 'Worker lease expired after the final attempt',
                updated_at = now()
            WHERE status IN ('parsing', 'indexing') AND lease_until < now() AND attempts >= %s
            """,
            (settings.max_attempts,),
        )
        row = conn.execute(
            """
            WITH candidate AS (
                SELECT j.id, p.document_id IS NOT NULL AS already_parsed
                FROM ingestion_jobs j LEFT JOIN parsed_documents p ON p.document_id = j.document_id
                WHERE j.attempts < %s AND (
                   (j.status IN ('queued', 'retrying') AND j.available_at <= now())
                   OR (j.status IN ('parsing', 'indexing') AND j.lease_until < now())
                )
                ORDER BY j.available_at, j.created_at
                LIMIT 1
                FOR UPDATE OF j SKIP LOCKED
            )
            UPDATE ingestion_jobs j
            SET status = CASE WHEN candidate.already_parsed THEN 'indexing' ELSE 'parsing' END,
                lease_token = %s, lease_until = now() + (%s * interval '1 second'),
                attempts = j.attempts + 1, error_code = NULL, error_detail = NULL, updated_at = now()
            FROM candidate, documents d
            WHERE j.id = candidate.id AND d.id = j.document_id
            RETURNING j.id, j.document_id, j.lease_token AS token, j.attempts,
                      d.name, d.file_type, d.original_path, d.sha256
            """,
            (settings.max_attempts, token, settings.lease_seconds),
        ).fetchone()
    return Job(**row) if row else None


def require_lease(conn, job: Job) -> None:
    """Raise LeaseLost unless this worker still holds the job; lock it for the rest of the transaction."""
    # Use the same document-before-job lock order as deletion.
    document = conn.execute("SELECT id FROM documents WHERE id = %s FOR KEY SHARE", (job.document_id,)).fetchone()
    if document is None:
        raise LeaseLost
    row = conn.execute(
        """
        SELECT id FROM ingestion_jobs WHERE id = %s AND lease_token = %s
            AND lease_until > now() FOR UPDATE
        """,
        (job.id, job.token),
    ).fetchone()
    if row is None:
        raise LeaseLost


def renew_lease(job: Job) -> bool:
    """Extend the lease; False when it was already lost."""
    with connection() as conn:
        cursor = conn.execute(
            """
            UPDATE ingestion_jobs SET lease_until = now() + (%s * interval '1 second')
            WHERE id = %s AND lease_token = %s AND lease_until > now()
            """,
            (get_settings().lease_seconds, job.id, job.token),
        )
        return bool(cursor.rowcount)


def publish_artifact(conn, job: Job, artifact: dict, preview_name: str | None) -> None:
    """Store the parsed artifact (and the Word preview's file name) and move the job on to indexing."""
    if preview_name:
        conn.execute("UPDATE documents SET preview_path = %s WHERE id = %s", (preview_name, job.document_id))
    conn.execute(
        "INSERT INTO parsed_documents (document_id, artifact) VALUES (%s, %s)",
        (job.document_id, Jsonb(artifact)),
    )
    conn.execute("UPDATE ingestion_jobs SET status = 'indexing', updated_at = now() WHERE id = %s", (job.id,))


def await_key(job: Job) -> None:
    """Park a parsed job until paid indexing is enabled."""
    with connection() as conn:
        require_lease(conn, job)
        conn.execute(
            """
            UPDATE ingestion_jobs SET status = 'awaiting_index', lease_token = NULL, lease_until = NULL,
                error_code = 'embedding_key_missing',
                error_detail = 'Parsed document is available. Enable paid indexing and add a key to publish vectors.',
                updated_at = now()
            WHERE id = %s
            """,
            (job.id,),
        )


def fail_job(job: Job, code: str, detail: str, *, retryable: bool) -> None:
    """Fail the job, or schedule a retry with exponential backoff while attempts remain."""
    with connection() as conn:
        require_lease(conn, job)
        retry = retryable and job.attempts < get_settings().max_attempts
        conn.execute(
            """
            UPDATE ingestion_jobs SET status = %s, error_code = %s, error_detail = %s, updated_at = now(),
                available_at = now() + (%s * interval '1 second'), lease_token = NULL, lease_until = NULL
            WHERE id = %s
            """,
            ("retrying" if retry else "failed", code, detail, 10 * 2 ** (job.attempts - 1), job.id),
        )
