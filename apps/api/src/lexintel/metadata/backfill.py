"""Re-run classification and metadata extraction on documents that are already parsed.

    python -m lexintel.metadata.backfill [--matter ID] [--model] [--dry-run]

Pages are not parsed again. User corrections (type and fields) are kept. A document whose type
changes gets new sections and passages and is queued for indexing again.
"""

import json
import logging
from argparse import ArgumentParser

from psycopg.types.json import Jsonb

from lexintel.config import settings
from lexintel.db import connection
from lexintel.metadata.extractor import AnswerServiceModel
from lexintel.metadata.service import enrich
from lexintel.parsing.pipeline import ParseError, assemble, pages_from_artifact

logger = logging.getLogger(__name__)


def refresh(artifact):
    """Fresh rule metadata for a stored artifact. Returns (artifact, chunks_changed)."""
    profile = artifact["profile"]
    pages, modes = pages_from_artifact(artifact)
    classification = profile.get("classification") or {}
    override = None
    if classification.get("method") == "user":
        override = {"type": profile["type"], "subtype": profile.get("subtype"), "method": "user"}
    rebuilt = assemble(
        pages,
        modes,
        profile.get("file_type", "pdf"),
        artifact.get("layout_blocks", []),
        artifact.get("tables", []),
        [w for w in artifact.get("warnings", []) if w.get("code") != "document_type_changed_after_layout"],
        profile.get("native_properties", {}),
        override=override,
    )
    for key in ("schema_version", "rendition", "sha256", "filename", "coordinate_system"):
        if key in artifact:
            rebuilt[key] = artifact[key]
    rebuilt.pop("preview_file", None)
    corrected = {key: value for key, value in profile["metadata"].items() if value.get("method") == "user"}
    rebuilt["profile"]["metadata"].update(corrected)
    rebuilt["profile"]["suggested_type"] = profile.get("suggested_type")
    rebuilt = json.loads(json.dumps(rebuilt))  # Stored artifacts hold lists where fresh ones hold tuples.
    return rebuilt, rebuilt["chunks"] != artifact["chunks"]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matter")
    parser.add_argument("--model", action="store_true", help="also call the answer service for each document")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model = AnswerServiceModel(settings.answer_url, timeout=settings.metadata_timeout) if args.model else None
    if args.model and not settings.answer_url:
        raise SystemExit("LEXINTEL_ANSWER_URL is not set")
    with connection() as conn:
        # Documents still being processed are left to the worker.
        query = """SELECT p.document_id, d.name FROM parsed_documents p JOIN documents d ON d.id = p.document_id
                   JOIN ingestion_jobs j ON j.document_id = d.id
                   WHERE j.status NOT IN ('queued', 'parsing', 'indexing', 'retrying')"""
        rows = conn.execute(
            query + (" AND d.matter_id = %s" if args.matter else ""), (args.matter,) if args.matter else ()
        ).fetchall()
    changed_types = 0
    for row in rows:
        with connection() as conn:
            artifact = conn.execute(
                "SELECT artifact FROM parsed_documents WHERE document_id = %s", (row["document_id"],)
            ).fetchone()["artifact"]
        before = artifact["profile"]["type"]
        try:
            updated, chunks_changed = refresh(artifact)
        except (ParseError, ValueError, KeyError) as error:
            logger.warning("%s: skipped (%s)", row["name"], type(error).__name__)
            continue
        if model:
            updated, model_changed = enrich(updated, model)
            chunks_changed = chunks_changed or model_changed
        after = updated["profile"]["type"]
        changed_types += before != after
        logger.info("%s: %s -> %s%s", row["name"], before, after, " (re-index)" if chunks_changed else "")
        if args.dry_run:
            continue
        with connection() as conn:
            conn.execute(
                "UPDATE parsed_documents SET artifact = %s WHERE document_id = %s", (Jsonb(updated), row["document_id"])
            )
            if chunks_changed:
                conn.execute("DELETE FROM document_chunks WHERE document_id = %s", (row["document_id"],))
                conn.execute(
                    """UPDATE ingestion_jobs SET status = 'queued', attempts = 0, available_at = now(),
                       lease_token = NULL, lease_until = NULL, error_code = NULL, error_detail = NULL, updated_at = now()
                       WHERE document_id = %s AND status NOT IN ('queued', 'parsing', 'indexing', 'retrying')""",
                    (row["document_id"],),
                )
    logger.info("%d documents, %d changed type%s", len(rows), changed_types, " (dry run)" if args.dry_run else "")


if __name__ == "__main__":
    main()
