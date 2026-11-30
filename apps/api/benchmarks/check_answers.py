"""Check the grounded-answer benchmark against local corpus exports."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


MATTERS = {
    "heldout": "053b86cb-6736-4c72-b07e-95325abaf5eb",
    "oracle": "525d5fcc-a847-44f4-a135-c91badf70dc3",
}
CATEGORIES = {"absent_fact", "false_premise", "other_matter"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(corpus):
    base = Path(__file__).resolve().parent
    data = load(base / "answers.json")
    problems = []
    if data.get("matters") != MATTERS:
        problems.append("answers.json: incorrect matters mapping")
    expected = {}
    passages = {}
    for matter, matter_id in MATTERS.items():
        suite = load(base / f"{matter}.json")
        docs = defaultdict(set)
        for doc in load(corpus / f"{matter_id}-documents.json"):
            docs[doc["sha256"]].add(doc["id"])
        chunks = defaultdict(list)
        for chunk in load(corpus / f"{matter_id}-chunks.json"):
            chunks[chunk["id"].split(":", 1)[0]].append(chunk["content"])
        for q in suite["questions"]:
            sha = (suite["documents"][q["document"]]["sha256"]
                   if matter == "heldout" else q["document"])
            expected[q["id"]] = (matter, q["question"])
            passages[q["id"]] = [
                content for doc_id in docs[sha] for content in chunks[doc_id]
            ]
            if not passages[q["id"]]:
                problems.append(f"{q['id']}: gold document has no passages")

    ids = Counter()
    answered = Counter()
    unanswerable = Counter()
    items = data.get("items", [])
    for item in items:
        ident = item.get("id")
        matter = item.get("matter")
        ids[ident] += 1
        if not isinstance(ident, str) or not ident:
            problems.append("Missing or invalid item ID")
        if matter not in MATTERS:
            problems.append(f"{ident}: invalid matter {matter!r}")
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            problems.append(f"{ident}: missing question")
        if item.get("answerable") is True:
            answered[ident] += 1
            if ident not in expected:
                problems.append(f"{ident}: unexpected answerable ID")
                continue
            if (matter, item.get("question")) != expected[ident]:
                problems.append(f"{ident}: matter or question differs from retrieval suite")
            if not isinstance(item.get("reference_answer"), str) or not item["reference_answer"].strip():
                problems.append(f"{ident}: missing reference answer")
            facts = item.get("required_facts")
            if not isinstance(facts, list) or not 1 <= len(facts) <= 3:
                problems.append(f"{ident}: expected 1–3 required facts")
                continue
            for i, fact in enumerate(facts, 1):
                if not isinstance(fact, dict):
                    problems.append(f"{ident}: fact {i} must be an object")
                    continue
                if not isinstance(fact.get("fact"), str) or not fact["fact"].strip():
                    problems.append(f"{ident}: fact {i} has no fact text")
                evidence = fact.get("evidence")
                if not isinstance(evidence, str) or not 8 <= len(evidence) <= 200:
                    problems.append(f"{ident}: fact {i} evidence must be 8–200 characters")
                elif not any(evidence in content for content in passages[ident]):
                    problems.append(f"{ident}: fact {i} evidence not in gold document")
        elif item.get("answerable") is False:
            unanswerable[matter] += 1
            if ident in expected:
                problems.append(f"{ident}: retrieval ID used for an unanswerable item")
            if item.get("category") not in CATEGORIES:
                problems.append(f"{ident}: invalid unanswerable category")
            if not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
                problems.append(f"{ident}: missing rationale")
        else:
            problems.append(f"{ident}: answerable must be a boolean")

    for ident, count in ids.items():
        if count != 1:
            problems.append(f"{ident}: appears {count} times")
    for ident in expected:
        if answered[ident] != 1:
            problems.append(f"{ident}: expected exactly one answerable item")
    for matter in MATTERS:
        if unanswerable[matter] != 10:
            problems.append(f"{matter}: expected 10 unanswerable items, got {unanswerable[matter]}")
    if problems:
        for problem in problems:
            print(problem)
        return 1
    print(f"OK: {sum(answered.values())} answerable and {sum(unanswerable.values())} unanswerable items; all evidence verified.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    args = parser.parse_args()
    try:
        return check(args.corpus)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Invalid benchmark or corpus: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
