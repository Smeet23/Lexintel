"""Re-run classification and metadata extraction on documents that are already parsed.

    python -m lexintel.metadata.backfill [--matter ID] [--model] [--dry-run]

Pages are not parsed again. User corrections (type and fields) are kept. A document whose type
changes gets new sections and passages and is queued for indexing again.
"""

import json
import logging
from argparse import ArgumentParser

from lexintel.config import get_settings
from lexintel.db import connection
from lexintel.documents.queries import get_artifact
from lexintel.metadata import queries
from lexintel.metadata.extractor import AnswerServiceModel
from lexintel.metadata.service import enrich
from lexintel.parsing.native_pdf import pages_from_artifact
from lexintel.parsing.pipeline import ParseError, assemble, rebuild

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
    model = (
        AnswerServiceModel(get_settings().answer_url, timeout=get_settings().metadata_timeout) if args.model else None
    )
    if args.model and not get_settings().answer_url:
        raise SystemExit("LEXINTEL_ANSWER_URL is not set")
    with connection() as conn:
        rows = queries.parsed_documents_at_rest(conn, args.matter)
    changed_types = 0
    for row in rows:
        with connection() as conn:
            artifact = get_artifact(conn, row["document_id"])
        before = artifact["profile"]["type"]
        try:
            updated, chunks_changed = refresh(artifact)
        except (ParseError, ValueError, KeyError) as error:
            logger.warning("%s: skipped (%s)", row["name"], type(error).__name__)
            continue
        if model:
            updated, model_changed = enrich(updated, model, rebuild=rebuild)
            chunks_changed = chunks_changed or model_changed
        after = updated["profile"]["type"]
        changed_types += before != after
        logger.info("%s: %s -> %s%s", row["name"], before, after, " (re-index)" if chunks_changed else "")
        if args.dry_run:
            continue
        with connection() as conn:
            queries.save_artifact(conn, row["document_id"], updated)
            if chunks_changed:
                queries.requeue_for_index(conn, row["document_id"], skip_active=True)
    logger.info("%d documents, %d changed type%s", len(rows), changed_types, " (dry run)" if args.dry_run else "")


if __name__ == "__main__":
    main()
