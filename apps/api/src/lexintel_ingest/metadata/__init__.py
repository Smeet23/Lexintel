"""Schema-driven metadata contracts and legacy profile integration."""
from .registry import REGISTRY, resolve_fields


def bind_schema(profile: dict) -> dict:
    """Annotate a legacy profile without claiming new fields were extracted.

    Legacy classification remains the source of truth for chunking. In particular,
    its judgment type includes court orders and cannot establish a finer subtype.
    """
    key = profile["type"] if profile["type"] in REGISTRY else "unknown"
    schema = REGISTRY[key]
    profile["metadata_schema"] = {"key": key, "version": schema.version, "family": schema.family}
    profile["metadata"].update({
        field.key: {"value": None, "status": "not_evaluated", "method": None, "sources": []}
        for field in resolve_fields(key) if field.key not in profile["metadata"]
    })
    return profile
