"""Response models for matter routes."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from lexintel.http.schemas import Strict

MatterStatus = Literal["processing", "error", "cancelled", "ready"]


class MatterResponse(Strict):
    id: UUID
    name: str
    created_at: datetime
    status: MatterStatus
    file_type: str  # pdf, docx, txt; "mixed" for several kinds; "" with no documents
    documents_count: int
    queries_count: int
    updated_at: datetime | None


class CreatedMatterResponse(MatterResponse):
    task_ids: list[UUID]


class CancelResponse(Strict):
    id: UUID
    cancelled: bool
    status: MatterStatus
