"""Base classes and shared pieces of the HTTP response contract.

Strict models describe shapes the API builds from table columns on each request: an undeclared field
is a bug, so validation rejects it. Stored models describe JSON read back from the database (artifacts,
saved answers); rows written by older versions may carry fields since retired, so extras pass through.
"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Stored(BaseModel):
    model_config = ConfigDict(extra="allow")


class SourceSpan(Stored):
    page_number: int | None
    start: int | None
    end: int | None
    text: str
    rectangles: list[Any] = []


class Deleted(Strict):
    id: UUID
    deleted: bool


class Health(Strict):
    status: str
