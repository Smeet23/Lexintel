"""How ingestion job statuses are presented to the frontend: per document, per matter and as progress."""

from collections import Counter

ACTIVE = {"queued", "parsing", "retrying"}
# job status -> (progress stage, step, percent, message)
STATUSES = {
    "queued": ("uploaded", 1, 12, "Document queued"),
    "parsing": ("chunking", 2, 35, "Extracting document content"),
    "retrying": ("chunking", 2, 35, "Waiting to retry processing"),
    # Searchable already; only model metadata is pending, so these do not count as processing.
    "extract_queued": ("ready", 3, 100, "Ready. Extracting document details"),
    "extracting": ("ready", 3, 100, "Ready. Extracting document details"),
    "ready": ("ready", 3, 100, "Ingestion complete"),
    "ready_with_warnings": ("ready", 3, 100, "Ingestion complete with warnings"),
    "failed": ("error", 3, 100, "Ingestion failed"),
    "cancelled": ("error", 3, 100, "Ingestion cancelled"),
}


def ui_status(statuses: list[str]) -> str:
    if any(status in ACTIVE for status in statuses):
        return "processing"
    if "failed" in statuses:
        return "error"
    if statuses and all(status == "cancelled" for status in statuses):
        return "cancelled"
    return "ready"


def matter_response(matter, documents):
    types = {doc["file_type"] for doc in documents}
    return {
        **matter,
        "status": ui_status([doc["ingestion_status"] for doc in documents]),
        "file_type": "mixed" if len(types) > 1 else next(iter(types), ""),
        "documents_count": len(documents),
        "queries_count": matter.get("queries_count", 0),
        "updated_at": max((doc["updated_at"] for doc in documents), default=None),
    }


def document_response(doc):
    return {key: value for key, value in doc.items() if key not in {"original_path", "preview_path"}} | {
        "status": ui_status([doc["ingestion_status"]]),
        "summary": None,
    }


def progress_snapshot(documents) -> dict | None:
    """One progress event summarising every document's job, or None when the matter has no documents."""
    counts = Counter(doc["ingestion_status"] for doc in documents)
    if not counts:
        return None

    active = [status for status in counts if status in ACTIVE]
    chosen = (
        min(active, key=lambda status: STATUSES[status][2])
        if active
        else (
            next(
                (
                    status
                    for status in (
                        "failed",
                        "extracting",
                        "extract_queued",
                        "ready_with_warnings",
                        "ready",
                        "cancelled",
                    )
                    if counts[status]
                ),
                "ready",
            )
        )
    )
    stage, step, _, message = STATUSES[chosen]
    progress = round(sum(STATUSES[status][2] * count for status, count in counts.items()) / len(documents))
    return {
        "stage": stage,
        "step": step,
        "total_steps": 3,
        "progress": progress,
        "overall_progress": progress,
        "message": message,
        "current": len(documents) - sum(counts[s] for s in active),
        "total": len(documents),
        "error": message if stage == "error" else None,
    }
