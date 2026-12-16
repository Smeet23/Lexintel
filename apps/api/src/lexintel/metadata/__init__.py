"""Schema-driven document classification and metadata extraction."""

from datetime import UTC, datetime

from lexintel.metadata.registry import REGISTRY, SCHEMA_VERSION, TYPES, describe, primary_date, resolve_fields

EXTRACTOR_VERSION = 1


def stamp(profile: dict, *, status: str, model: str | None = None, error: str | None = None) -> dict:
    """Record which contract and extractor produced the profile's metadata."""
    kind = profile["type"] if profile["type"] in TYPES else "unknown"
    profile["metadata_schema"] = {
        "key": kind,
        "subtype": profile.get("subtype"),
        "version": SCHEMA_VERSION,
        "family": REGISTRY[kind].family,
    }
    profile["extraction"] = {
        "status": status,
        "schema_version": SCHEMA_VERSION,
        "extractor_version": EXTRACTOR_VERSION,
        "model": model,
        "error": error,
        "ran_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return profile


__all__ = ["REGISTRY", "SCHEMA_VERSION", "TYPES", "describe", "primary_date", "resolve_fields", "stamp"]
