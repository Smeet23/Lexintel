"""Response models for document routes."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from lexintel.http.schemas import SourceSpan, Stored, Strict
from lexintel.matters.schemas import MatterStatus

IngestionStatus = Literal[
    "queued", "parsing", "indexing", "retrying", "awaiting_index", "ready", "ready_with_warnings", "failed", "cancelled"
]


class IngestionWarning(Stored):
    code: str
    page: int | None = None
    table: str | None = None
    error_type: str | None = None


class DocumentResponse(Strict):
    id: UUID
    matter_id: UUID
    name: str
    file_type: Literal["pdf", "docx", "txt"]
    sha256: str
    created_at: datetime
    status: MatterStatus
    task_id: UUID
    ingestion_status: IngestionStatus
    attempts: int
    error_code: str | None
    error_detail: str | None
    updated_at: datetime
    available_at: datetime
    embedding_requests: int
    embedding_tokens: int
    document_type: str | None
    document_subtype: str | None
    document_title: str | None
    document_date: str | None  # YYYY-MM-DD, only when found
    jurisdiction: str | None
    extraction_status: str | None
    classification_method: str | None
    warnings: list[IngestionWarning]
    chunk_count: int
    summary: None


class ChunkResponse(Strict):
    id: str  # the published chunk's id, or "<document id>:<ordinal>" before indexing
    content: str
    source_spans: list[SourceSpan]
    section_type: str
    section_name: str
    chunk_sequence: int
    page_num: str
    concepts: list[str]
