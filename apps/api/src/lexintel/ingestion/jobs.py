"""SQL for ingestion jobs: claim with a lease, renew it, check it, and move the job between statuses.

A job has two phases on one row. Parsing (`queued`, `retrying`, `parsing`) publishes the artifact with
rule metadata, so the document is searchable at once. Model metadata (`extract_queued`, `extracting`)
runs afterwards, and parse work is always claimed first.
"""

from dataclasses import dataclass
from uuid import UUID, uuid4

from lexintel.config import get_settings
from lexintel.db import connection
from lexintel.documents.queries import split_artifact


class LeaseLost(Exception):
    pass


class JobFailure(Exception):
    """A job step failed; `retryable` failures are retried with backoff while attempts remain."""

    def __init__(self, code: str, detail: str, *, retryable: bool = False):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.retryable = retryable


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
    status: str  # the phase claimed: "parsing" or "extracting"


def claim_job() -> Job | None:
    token, settings = uuid4(), get_settings()
    with connection() as conn:
        conn.execute(
            """
            UPDATE ingestion_jobs SET status = 'failed', lease_token = NULL, lease_until = NULL,
                error_code = 'attempts_exhausted', error_detail = 'Worker lease expired after the final attempt',
                updated_at = now()
            WHERE status = 'parsing' AND lease_until < now() AND attempts >= %s
            """,
            (settings.max_attempts,),
        )
        # The document is published before extraction, so an extraction that keeps dying just ends.
        # Its artifact is updated before its job: the API locks them in that order.
        conn.execute(
            """
            UPDATE parsed_documents p SET artifact = jsonb_set(p.artifact, '{profile,extraction,status}', '"partial"')
            FROM ingestion_jobs j
            WHERE j.document_id = p.document_id AND j.status = 'extracting' AND j.lease_until < now()
                AND j.attempts >= %s AND p.artifact #>> '{profile,extraction,status}' = 'running'
            """,
            (settings.max_attempts,),
        )
        conn.execute(
            """
            UPDATE ingestion_jobs SET status = 'ready', lease_token = NULL, lease_until = NULL, updated_at = now()
            WHERE status = 'extracting' AND lease_until < now() AND attempts >= %s
            """,
            (settings.max_attempts,),
        )
        row = conn.execute(
            """
            WITH candidate AS (
                SELECT j.id, j.status IN ('extract_queued', 'extracting') AS extract
                FROM ingestion_jobs j
                WHERE j.attempts < %s AND (
                   (j.status IN ('queued', 'retrying', 'extract_queued') AND j.available_at <= now())
                   OR (j.status IN ('parsing', 'extracting') AND j.lease_until < now())
                )
                ORDER BY j.status IN ('extract_queued', 'extracting'), j.available_at, j.created_at
                LIMIT 1
                FOR UPDATE OF j SKIP LOCKED
            )
            UPDATE ingestion_jobs j
            SET status = CASE WHEN candidate.extract THEN 'extracting' ELSE 'parsing' END,
                lease_token = %s, lease_until = now() + (%s * interval '1 second'),
                attempts = j.attempts + 1, error_code = NULL, error_detail = NULL, updated_at = now()
            FROM candidate, documents d
            WHERE j.id = candidate.id AND d.id = j.document_id
            RETURNING j.id, j.document_id, j.lease_token AS token, j.attempts,
                      d.name, d.file_type, d.original_path, d.sha256, j.status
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


def publish_artifact(conn, job: Job, artifact: dict, preview_name: str | None, *, extract: bool) -> None:
    """Store the parsed artifact (and the Word preview's file name); queue model metadata or finish.

    The insert fills the search passages through a trigger; the ranking service embeds them locally.
    """
    if preview_name:
        conn.execute("UPDATE documents SET preview_path = %s WHERE id = %s", (preview_name, job.document_id))
    conn.execute(
        "INSERT INTO parsed_documents (document_id, artifact, source) VALUES (%s, %s, %s)",
        (job.document_id, *split_artifact(artifact)),
    )
    if extract:
        queue_extraction(conn, job.document_id)
    else:
        finish_job(conn, job, has_warnings=bool(artifact["warnings"]))


def queue_extraction(conn, document_id) -> bool:
    """Queue model metadata for a published document; False while its job is still parsing or extracting."""
    row = conn.execute(
        """
        UPDATE ingestion_jobs SET status = 'extract_queued', attempts = 0, available_at = now(),
            lease_token = NULL, lease_until = NULL, error_code = NULL, error_detail = NULL, updated_at = now()
        WHERE document_id = %s AND status IN ('parsing', 'ready', 'ready_with_warnings')
        RETURNING id
        """,
        (document_id,),
    ).fetchone()
    return row is not None


def finish_job(conn, job: Job, *, has_warnings: bool) -> None:
    conn.execute(
        """
        UPDATE ingestion_jobs SET status = %s, lease_token = NULL, lease_until = NULL, updated_at = now()
        WHERE id = %s
        """,
        ("ready_with_warnings" if has_warnings else "ready", job.id),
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
