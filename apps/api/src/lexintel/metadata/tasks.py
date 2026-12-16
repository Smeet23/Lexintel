"""Run model metadata extraction for one stored document, outside the request that asked for it."""

import logging
import time
from uuid import UUID

from lexintel.db import connection
from lexintel.documents.queries import get_artifact
from lexintel.metadata import extractor, queries
from lexintel.metadata.service import enrich, merge_model_metadata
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
    if artifact is None or model is None:
        return
    # The model call can take minutes: run it with no transaction open, then merge into the current row.
    updated, changed = enrich(artifact, model, rebuild=rebuild)
    with connection() as conn:
        current = get_artifact(conn, document_id, lock=True)
        if current is None:
            return
        if changed and current["profile"]["type"] == artifact["profile"]["type"]:
            queries.store(conn, document_id, updated, chunks_changed=True)
        else:
            queries.store(conn, document_id, merge_model_metadata(current, updated), chunks_changed=False)
