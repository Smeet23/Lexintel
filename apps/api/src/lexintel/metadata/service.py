"""Artifact-level metadata operations shared by the worker and the API."""

import copy
import logging
from collections.abc import Callable
from datetime import UTC, datetime

from lexintel.metadata import stamp
from lexintel.metadata.extractor import ModelError, StructuredModel, extract_with_model
from lexintel.metadata.normalize import parse_date
from lexintel.metadata.registry import REGISTRY, TYPES, ValueType, describe, resolve_fields
from lexintel.metadata.rules import derive_document_date
from lexintel.parsing.native_pdf import pages_from_artifact
from lexintel.parsing.text import make_field

logger = logging.getLogger(__name__)

# Recomputes an artifact's structure for a new document type: parsing.pipeline.rebuild.
Rebuild = Callable[..., dict]


class CorrectionError(ValueError):
    pass


def enrich(artifact, model: StructuredModel, *, rebuild: Rebuild):
    """Run model classification and extraction on a parsed artifact. Never raises for model failures.

    `rebuild` is parsing.pipeline.rebuild, used when the model changes the document type.
    Returns the (possibly rebuilt) artifact and whether its chunks changed. The given artifact is left
    as it was, so the caller can compare it with the stored one.
    """
    pages, _ = pages_from_artifact(artifact)
    artifact = artifact | {"profile": copy.deepcopy(artifact["profile"])}
    changed = False
    try:
        profile = artifact["profile"]
        if extract_with_model(profile, pages, model):
            rebuilt = rebuild(artifact, profile["type"], profile.get("subtype"), method="model")
            rebuilt["profile"]["classification"] = profile["classification"]
            rebuilt["preview_file"] = artifact.get("preview_file")
            keep_corrections(profile, rebuilt["profile"])
            artifact, changed = rebuilt, True
            extract_with_model(artifact["profile"], pages, model, classify=False)
    except ModelError as error:
        logger.warning("Metadata model unavailable: %s", error)
        stamp(artifact["profile"], status="partial", error=str(error))
    except Exception as error:  # A metadata failure must never fail ingestion.
        logger.exception("Metadata extraction failed")
        stamp(artifact["profile"], status="partial", error=type(error).__name__)
    return artifact, changed


def keep_corrections(source, target):
    """Copy the user's field corrections from one profile to another, where its type has those fields."""
    allowed = {field.key for field in resolve_fields(target["type"], target.get("subtype"))}
    target["metadata"].update(
        {k: v for k, v in source["metadata"].items() if v.get("method") == "user" and k in allowed}
    )
    derive_document_date(target)


def merge_model_metadata(current, updated):
    """Apply a background extraction to the latest artifact without overwriting user corrections."""
    merged = copy.deepcopy(current)
    profile, fresh = merged["profile"], updated["profile"]
    if profile["type"] != fresh["type"]:
        return merged  # The type was corrected while the model ran; its fields no longer apply.
    for key, field in fresh["metadata"].items():
        if profile["metadata"].get(key, {}).get("method") != "user":
            profile["metadata"][key] = field
    profile["extraction"] = fresh["extraction"]
    profile["subtype"] = profile.get("subtype") or fresh.get("subtype")
    derive_document_date(profile)
    return merged


def _typed(field, value):
    if value is None:
        return None
    if field.multiple:
        if not isinstance(value, list):
            raise CorrectionError(f"{field.key} expects a list")
        return [_single(field, item) for item in value]
    return _single(field, value)


def _single(field, value):
    kind = field.value_type
    if kind == ValueType.DATE:
        parsed = parse_date(str(value))
        if not parsed:
            raise CorrectionError(f"{field.key} expects a date as YYYY-MM-DD")
        return parsed
    if kind == ValueType.PARTY:
        if not isinstance(value, dict) or not str(value.get("name", "")).strip():
            raise CorrectionError(f"{field.key} expects {{name, role}}")
        return {"name": str(value["name"]).strip(), "role": (str(value.get("role") or "").strip().lower() or None)}
    if kind == ValueType.MONEY:
        if not isinstance(value, dict) or not isinstance(value.get("amount"), (int, float)):
            raise CorrectionError(f"{field.key} expects {{amount, currency}}")
        return {"amount": value["amount"], "currency": value.get("currency")}
    if kind == ValueType.DURATION:
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("value"), (int, float))
            or value.get("unit") not in {"days", "weeks", "months", "years"}
        ):
            raise CorrectionError(f"{field.key} expects {{value, unit}}")
        return {"value": value["value"], "unit": value["unit"]}
    if kind == ValueType.LABEL:
        if value not in field.choices:
            raise CorrectionError(f"{field.key} must be one of {', '.join(field.choices)}")
        return value
    text = str(value).strip()
    if not text:
        raise CorrectionError(f"{field.key} cannot be empty; send null to clear it")
    return text


def apply_corrections(artifact, *, rebuild: Rebuild, document_type=None, subtype=None, fields=None):
    """Apply user corrections. `rebuild` is parsing.pipeline.rebuild. Returns (artifact, chunks_changed)."""
    changed = False
    profile = artifact["profile"]
    if document_type is not None:
        if document_type not in TYPES:
            raise CorrectionError("Unknown document type")
        if subtype is not None and subtype not in REGISTRY[document_type].subtypes:
            raise CorrectionError("Unknown subtype for this document type")
        if document_type != profile["type"]:
            rebuilt = rebuild(artifact, document_type, subtype, method="user")
            keep_corrections(profile, rebuilt["profile"])
            artifact, profile, changed = rebuilt, rebuilt["profile"], True
        else:
            profile["subtype"] = subtype
            profile.setdefault("classification", {"type": document_type}).update(
                subtype=subtype, method="user", confident=True
            )
            profile.setdefault("metadata_schema", {})["subtype"] = subtype
    if fields:
        definitions = {field.key: field for field in resolve_fields(profile["type"], profile.get("subtype"))}
        now = datetime.now(UTC).isoformat(timespec="seconds")
        for key, value in fields.items():
            if key not in definitions or key == "document_date":
                raise CorrectionError(f"{key} is not a field of this document type")
            previous = profile["metadata"].get(key)
            typed = _typed(definitions[key], value)
            entry = make_field(typed, [], method="user", status="found" if typed not in (None, []) else "not_found")
            entry |= {"corrected_at": now}
            if previous and previous.get("method") != "user":
                entry["previous"] = {k: previous.get(k) for k in ("value", "status", "method", "sources")}
            elif previous and "previous" in previous:
                entry["previous"] = previous["previous"]
            profile["metadata"][key] = entry
        derive_document_date(profile)
    return artifact, changed


def metadata_view(artifact):
    """The document's classification and fields with their schema, without page text."""
    profile = artifact["profile"]
    kind = profile["type"] if profile["type"] in TYPES else "unknown"
    subtype = profile.get("subtype")
    fields = [field.as_dict() for field in resolve_fields(kind, subtype)]
    return {
        "type": kind,
        "subtype": subtype,
        "classification": profile.get("classification"),
        "schema": describe(kind),
        "fields": fields,
        "values": profile["metadata"],
        "extraction": profile.get("extraction"),
        "page_count": profile.get("page_count"),
        "file_type": profile.get("file_type"),
    }
