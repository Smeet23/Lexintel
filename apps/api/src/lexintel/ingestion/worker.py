"""Run leased ingestion jobs: parse in a subprocess and publish the artifact, then extract model metadata."""

import contextlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import psycopg

from lexintel.config import get_settings
from lexintel.db import connection
from lexintel.documents.queries import get_artifact
from lexintel.ingestion.jobs import (
    Job,
    JobFailure,
    LeaseLost,
    claim_job,
    fail_job,
    finish_job,
    publish_artifact,
    renew_lease,
    require_lease,
)
from lexintel.metadata import extractor, tasks
from lexintel.metadata.queries import mark_extraction_partial

logger = logging.getLogger(__name__)

__all__ = ["Job", "LeaseLost", "claim_job", "main", "run_once"]


def _heartbeat(job: Job, stop: Event, lost: Event) -> None:
    while not stop.wait(15):
        try:
            if not renew_lease(job):
                lost.set()
                return
        except psycopg.Error:
            logger.warning("Could not renew the ingestion lease for job %s", job.id)


def _run_parser(job: Job, directory: Path, lost: Event) -> dict:
    path = get_settings().storage / job.original_path
    with path.open("rb") as original:
        if sha256(original.read()).hexdigest() != job.sha256:
            raise JobFailure("source_changed", "Original file does not match its recorded hash")
    parser_environment = {key: value for key, value in os.environ.items() if key != "DATABASE_URL"}
    task = subprocess.Popen(
        [sys.executable, "-m", "lexintel.parsing.pipeline", str(path), job.file_type, str(directory)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=parser_environment,
        start_new_session=True,
    )
    deadline = time.monotonic() + get_settings().parser_timeout
    try:
        while task.poll() is None:
            if lost.wait(0.25):
                raise LeaseLost
            if time.monotonic() >= deadline:
                raise JobFailure("parser_timeout", "Document processing exceeded its time limit", retryable=True)
    finally:
        if task.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(task.pid, signal.SIGKILL)
            task.wait()

    if task.returncode:
        detail = "The parser could not read this document"
        failure = directory / "failure.json"
        if failure.is_file():
            detail = json.loads(failure.read_text())["detail"]
        raise JobFailure("parse_failed", detail, retryable=task.returncode < 0)

    return json.loads((directory / "artifact.json").read_text())


def _save_artifact(job: Job, artifact: dict, directory: Path) -> None:
    temporary_preview = artifact.pop("preview_file")
    artifact["sha256"] = job.sha256
    artifact["filename"] = job.name
    extract = extractor.default_model() is not None
    if extract:
        artifact["profile"].setdefault("extraction", {}).update(status="running", started_at=time.time())
    preview_path = None
    try:
        with connection() as conn:
            require_lease(conn, job)
            if temporary_preview:
                preview_path = get_settings().storage / f"{job.document_id}.{job.token}.preview.pdf"
                os.replace(directory / temporary_preview, preview_path)
            publish_artifact(conn, job, artifact, preview_path.name if preview_path else None, extract=extract)
    except Exception:
        if preview_path:
            preview_path.unlink(missing_ok=True)
        raise


def _extract(job: Job) -> None:
    """Model metadata for a published document. A failure leaves rule metadata and still finishes the job."""
    tasks.run_extraction(job.document_id)
    with connection() as conn:
        artifact = get_artifact(conn, job.document_id)
        # A finished job never leaves "running" behind. Artifact before job: the API's lock order.
        mark_extraction_partial(conn, job.document_id)
        require_lease(conn, job)
        finish_job(conn, job, has_warnings=bool(artifact and artifact["warnings"]))


def _fail(job: Job, error: JobFailure) -> None:
    fail_job(job, error.code, error.detail, retryable=error.retryable)


def run_once() -> bool:
    job = claim_job()
    if job is None:
        return False
    stopped, lost = Event(), Event()
    heartbeat = Thread(target=_heartbeat, args=(job, stopped, lost), daemon=True)
    heartbeat.start()
    try:
        if job.status == "extracting":
            _extract(job)
            return True
        with connection() as conn:
            existing = get_artifact(conn, job.document_id)
            if existing is not None:
                # Already published (a job requeued after parsing): nothing left to do.
                mark_extraction_partial(conn, job.document_id)
                require_lease(conn, job)
                finish_job(conn, job, has_warnings=bool(existing["warnings"]))
                return True
        with TemporaryDirectory(prefix=".parse-", dir=get_settings().storage) as raw_directory:
            directory = Path(raw_directory)
            _save_artifact(job, _run_parser(job, directory, lost), directory)
    except LeaseLost:
        logger.info("Job %s was cancelled or its lease expired", job.id)
    except JobFailure as error:
        try:
            _fail(job, error)
        except LeaseLost:
            logger.info("Job %s ended after its lease expired", job.id)
        logger.info("Job %s stopped with %s", job.id, error.code)
    except Exception as error:
        with contextlib.suppress(LeaseLost, psycopg.Error):
            _fail(job, JobFailure("worker_error", "Unexpected ingestion worker error", retryable=True))
        logger.error("Job %s failed with %s", job.id, type(error).__name__)
    finally:
        stopped.set()
        heartbeat.join()
    return True


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("Ingestion worker started on %s", socket.gethostname())
    while True:
        try:
            if run_once():
                continue
        except psycopg.Error as error:
            logger.warning("Database unavailable to worker: %s", type(error).__name__)
        time.sleep(1)


if __name__ == "__main__":
    main()
