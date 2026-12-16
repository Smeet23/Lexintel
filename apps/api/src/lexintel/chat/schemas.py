"""Request and response models for questions, conversations and query history."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, StringConstraints

from lexintel.http.schemas import SourceSpan, Stored, Strict

AnswerStatus = Literal["retrieval_only", "error", "answered", "abstained", "unsupported"]


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    conversation_id: UUID | None = None
    include_legal_research: bool = False


class Source(Stored):
    """A retrieved passage, as returned and as saved with the question."""

    chunk_id: str
    document_id: str
    document_name: str
    page_num: str
    page_label: str
    pages: list[int]
    section_name: str
    source_type: Literal["document"]
    source_path: str
    content: str
    retrieval_method: str  # bm25, hybrid_reranked
    source_spans: list[SourceSpan]


class GroundedCitation(Stored):
    """A verified quote supporting a claim in the answer, located in its passage."""

    chunk_id: str | None
    document_id: str | None
    document_name: str | None
    page_label: str | None
    marker: int
    quote: str
    page_number: int | None
    start: int | None
    end: int | None


class Verification(Strict):
    claims_total: int
    claims_verified: int
    claims_dropped: int


class AskResponse(Strict):
    answer: str
    sources: list[Source]
    citations: list[GroundedCitation]
    matter_id: UUID
    query: str
    query_id: UUID
    conversation_id: UUID
    model: str
    tokens_used: int
    local_tokens: int
    answer_status: AnswerStatus
    verification: Verification


class ConversationSummary(Strict):
    id: UUID
    created_at: datetime
    updated_at: datetime
    message_count: int
    title: str | None
    last_message_preview: str | None


class CreatedConversation(Strict):
    id: UUID
    created_at: datetime
    title: None


class QueryRecord(Strict):
    id: UUID
    question: str
    answer: str
    citations: list[Source]
    created_at: datetime
    # Present when an answer was generated; retrieval-only queries have neither.
    verified_citations: list[GroundedCitation] | None = None
    answer_status: AnswerStatus | None = None


class ConversationDetail(Strict):
    id: UUID
    matter_id: UUID
    created_at: datetime
    title: str | None
    updated_at: datetime
    queries: list[QueryRecord]


class DeletedQueries(Strict):
    matter_id: UUID
    deleted_count: int
