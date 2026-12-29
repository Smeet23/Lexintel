"""Model metadata extraction for one published document, run by the worker's extraction phase."""

import logging
import time
from uuid import UUID

from lexintel.db import connection
from lexintel.documents.queries import get_artifact
from lexintel.metadata import extractor, queries
from lexintel.metadata.service import enrich, keep_corrections, merge_model_metadata
from lexintel.parsing.pipeline import rebuild

logger = logging.getLogger(__name__)


def mark_running(conn, document_id: UUID, artifact: dict) -> None:
    artifact["profile"].setdefault("extraction", {}).update(status="running", started_at=time.time())
    queries.save_artifact(conn, document_id, artifact)


def run_extraction(document_id: UUID) -> None:
    try:
        extract(document_id)
    except Exception:
        logger.exception("Background metadata extraction failed")
        with connection() as conn:
            queries.mark_extraction_partial(conn, document_id)


def extract(document_id: UUID) -> None:
    model = extractor.default_model()
    with connection() as conn:
        artifact = get_artifact(conn, document_id)
    if artifact is None:
        return
    if model is None:  # The model was switched off after the job was queued.
        with connection() as conn:
            queries.mark_extraction_partial(conn, document_id)
        return
    # The model call can take minutes: run it with no transaction open, then merge into the current row.
    updated, changed = enrich(artifact, model, rebuild=rebuild)
    with connection() as conn:
        current = get_artifact(conn, document_id, lock=True)
        if current is None:
            return
        profile = current["profile"]
        user_typed = (profile.get("classification") or {}).get("method") == "user"
        if changed and profile["type"] == artifact["profile"]["type"] and not user_typed:
            keep_corrections(profile, updated["profile"])  # made while the model ran
            queries.save_artifact(conn, document_id, updated)
        else:
            queries.save_artifact(conn, document_id, merge_model_metadata(current, updated))
