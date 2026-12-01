"""Evaluate grounded answers through the API without a model judge."""

import argparse
import json
import math
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import httpx

from lexintel.chat.grounding import normalize


def fact_supported(evidence, quote):
    evidence, quote = normalize(evidence), normalize(quote)
    if not evidence or not quote:
        return False
    if evidence in quote or quote in evidence:
        return True
    match = SequenceMatcher(None, evidence, quote, autojunk=False).find_longest_match()
    return match.size >= 0.6 * len(evidence)


def score(item, response, seconds):
    status = response["answer_status"]
    facts = [
        {
            "fact": fact["fact"],
            "evidence": fact["evidence"],
            "supported": any(fact_supported(fact["evidence"], c["quote"]) for c in response["citations"]),
            "retrieved": any(normalize(fact["evidence"]) in normalize(s["content"]) for s in response["sources"]),
        }
        for fact in item.get("required_facts", [])
    ]
    return {
        "id": item["id"],
        "matter": item["matter"],
        "question": item["question"],
        "answerable": item["answerable"],
        "status": status,
        "correct_abstention": not item["answerable"] and status in {"abstained", "unsupported"},
        "false_abstention": item["answerable"] and status != "answered",
        "facts": facts,
        "all_facts_supported": bool(facts) and all(f["supported"] for f in facts),
        "seconds": seconds,
        "local_tokens": response["local_tokens"],
        "verification": response["verification"],
        "response": response,
    }


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)] if values else 0


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    facts = [f for r in rows for f in r["facts"]]
    total = sum(r["verification"]["claims_total"] for r in rows)
    verified = sum(r["verification"]["claims_verified"] for r in rows)
    summary = {}
    for label, group in (("Answerable", answerable), ("Unanswerable", unanswerable)):
        for status in ("answered", "abstained", "unsupported", "error", "retrieval_only"):
            summary[f"{label}: {status}"] = sum(r["status"] == status for r in group)
    summary.update(
        {
            "Correct abstention": f"{sum(r['correct_abstention'] for r in rows)}/{len(unanswerable)}",
            "False abstention": f"{sum(r['false_abstention'] for r in rows)}/{len(answerable)}",
            "Fact support": f"{sum(f['supported'] for f in facts)}/{len(facts)}",
            "All facts supported": f"{sum(r['all_facts_supported'] for r in answerable)}/{len(answerable)}",
            "Evidence retrieved": f"{sum(f['retrieved'] for f in facts)}/{len(facts)}",
            "Citation validity": f"{verified}/{total}",
            "Latency p50 (s)": round(percentile([r["seconds"] for r in rows], 0.5), 3),
            "Latency p95 (s)": round(percentile([r["seconds"] for r in rows], 0.95), 3),
            "Local tokens": sum(r["local_tokens"] for r in rows),
        }
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--suite", type=Path, default=Path(__file__).with_name("answers.json"))
    parser.add_argument("--only", choices=["heldout", "oracle"])
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text())
    rows = []
    with httpx.Client(timeout=120, trust_env=False) as client:
        for item in suite["items"]:
            if args.only and args.only != item["matter"]:
                continue
            url = f"{args.api.rstrip('/')}/matters/{suite['matters'][item['matter']]}"
            started = perf_counter()
            response = client.post(f"{url}/ask", json={"question": item["question"]})
            seconds = perf_counter() - started
            response.raise_for_status()
            body = response.json()
            try:
                rows.append(score(item, body, seconds))
            finally:
                client.delete(f"{url}/conversations/{body['conversation_id']}").raise_for_status()
    summary = summarize(rows)
    print("| Metric | Value |\n| --- | --- |")
    for label, value in summary.items():
        print(f"| {label} | {value} |")
    args.output.write_text(json.dumps({"summary": summary, "items": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
