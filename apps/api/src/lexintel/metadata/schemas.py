"""Response models for schemas and per-document metadata."""

from typing import Any

from pydantic import BaseModel, Field

from lexintel.http.schemas import SourceSpan, Stored, Strict
from lexintel.metadata.registry import Status, ValueType


class FieldDefinition(Strict):
    key: str
    label: str
    description: str
    value_type: ValueType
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


class PreviousValue(Stored):
    value: Any
    status: Status
    method: str | None


class MetadataValue(Stored):
    value: Any
    status: Status
    method: str | None  # rule, model, user, derived, recognized_court
    sources: list[SourceSpan]
    raw: str | None = None  # the text as written, when the value was normalized
    candidates: list[Any] | None = None  # the competing values of an ambiguous field
    previous: PreviousValue | None = None  # what a user correction replaced
    rejected: int | None = None  # model values dropped for lack of a verifiable quote
    corrected_at: str | None = None
    confirmed_by: str | None = None


class Alternative(Stored):
    type: str
    score: float


class Classification(Stored):
    type: str
    subtype: str | None
    method: str  # rule, model, user
    confident: bool
    score: float | None = None
    evidence: list[SourceSpan] = []
    alternatives: list[Alternative] = []
    rule_type: str | None = None  # what the rules said before a model or user override
    rule_subtype: str | None = None
    confirmed_by: str | None = None  # "model" when the model agreed with the rules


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
    classification: Classification | None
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
