"""Response models for schemas and per-document metadata."""

from typing import Any

from pydantic import BaseModel, Field

from lexintel.http.schemas import SourceSpan, Stored, Strict


class FieldDefinition(Strict):
    key: str
    label: str
    description: str
    value_type: str
    multiple: bool
    exclusions: list[str]
    choices: list[str]
    group: str


class SchemaDescription(Strict):
    key: str
    label: str
    family: str
    version: int
    subtypes: list[str]
    primary_date: str | None
    fields: list[FieldDefinition]
    subtype_fields: dict[str, list[FieldDefinition]]


class MetadataValue(Stored):
    value: Any
    status: str  # found, not_found, ambiguous, conflicting, conditional, unreadable, not_applicable
    method: str  # rule, model, user, derived, ...
    sources: list[SourceSpan]


class Extraction(Stored):
    status: str  # rules, running, complete, partial
    schema_version: int | None = None
    extractor_version: int | None = None
    model: str | None = None
    error: str | None = None
    ran_at: str | None = None
    started_at: float | None = None


class DocumentMetadataResponse(Strict):
    type: str
    subtype: str | None
    classification: dict[str, Any] | None
    schema_: SchemaDescription = Field(alias="schema")
    fields: list[FieldDefinition]
    values: dict[str, MetadataValue]
    extraction: Extraction | None
    page_count: int | None
    file_type: str | None


class MetadataCorrection(BaseModel):
    type: str | None = None
    subtype: str | None = None
    fields: dict | None = None
