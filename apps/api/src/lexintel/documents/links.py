"""Link an amendment's references to the agreement it amends, when the matter holds exactly one match."""

import re


def _normalize(title):
    return " ".join(re.findall(r"\w+", title.casefold()))


def link_known_agreements(candidates, artifact):
    """Set target_document_id/target_node_id on the artifact's references. `candidates` are the matter's
    agreements (id, metadata, sections)."""
    references = artifact["references"]
    targets = {}
    for reference in references:
        if reference["relation"] != "amends_document" or not reference["target_date"]:
            continue
        matches = []
        for item in candidates:
            metadata = item["metadata"]
            title = metadata["title"]["value"]
            dates = {metadata.get(field, {}).get("value") for field in ("agreement_date", "effective_date")}
            if (
                title
                and _normalize(title) == _normalize(reference["target_title"])
                and reference["target_date"] in dates
            ):
                matches.append(item)
        if len(matches) == 1:
            target = matches[0]
            reference["target_document_id"] = str(target["id"])
            targets[target["id"]] = target
    if len(targets) == 1:
        target = next(iter(targets.values()))
        for reference in references:
            if reference["relation"] not in {"amends", "deletes", "replaces", "restates"}:
                continue
            matches = [node for node in target["sections"] if node["label"] == reference["target_label"]]
            if len(matches) == 1:
                reference["target_document_id"] = str(target["id"])
                reference["target_node_id"] = matches[0]["id"]
