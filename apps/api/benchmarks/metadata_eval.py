"""Score document classification and metadata extraction against labelled documents.

    PYTHONPATH=src uv run python benchmarks/metadata_eval.py [--split dev|heldout|gujarat|all]
        [--model http://127.0.0.1:8002] [--report out.md]

Rules-only by default. With --model, uncertain documents are classified by the model and every
schema field is offered to it; model replies are cached under .cache/metadata-model so reruns are free.
PDFs are read from their text layer only (no OCR, no layout model), so scanned pages count as unreadable.
"""

import json
import os
import re
import sys
import time
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from lexintel_ingest.metadata import stamp
from lexintel_ingest.metadata.extractor import AnswerServiceModel, ModelError, extract_with_model
from lexintel_ingest.metadata.rules import extract_rule_fields
from lexintel_ingest.pipeline import _text_page
from lexintel_ingest.structure import classify, extract_metadata

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CACHE = REPO / ".cache"
FIXTURES = HERE / "fixtures" / "metadata"
GUJARAT = Path(os.getenv("LEXINTEL_GUJARAT_CORPUS", REPO.parent / "gujarat-legal-corpus"))


def load_pages(path):
    if path.suffix == ".txt":
        return [_text_page(path)]
    from lexintel_ingest.pdf_pages import load_pdf

    try:
        pages, _, _ = load_pdf(path)
    except Exception:
        pages = []
    return pages


def documents(split):
    out = []
    if split in {"dev", "all"}:
        for item in json.loads((FIXTURES / "dev.json").read_text())["documents"]:
            if item["file"].startswith("repo:"):
                path = REPO / item["file"][5:]
            else:
                path = CACHE / "metadata-gold" / Path(item["file"]).name
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with urlopen(Request(item["url"], headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as response:
                        path.write_bytes(response.read())
            out.append(("dev", path, item))
    if split in {"heldout", "all"}:
        for item in json.loads((FIXTURES / "heldout.json").read_text())["documents"]:
            out.append(("heldout", FIXTURES / "heldout" / item["file"], item))
    if split in {"gujarat", "all"} and GUJARAT.exists():
        # The download manifest that maps files to index rows was not kept, so only the family is known:
        # every indexed item is an act, rules, regulation, notification or circular.
        for path in sorted((GUJARAT / "files").glob("*.pdf")):
            out.append(
                ("gujarat", path, {"file": path.name, "type": "statute|notification", "subtype": None, "fields": {}})
            )
    return out


class CachedModel:
    def __init__(self, inner):
        self.inner, self.name, self.calls, self.seconds = inner, inner.name, 0, 0.0
        self.directory = CACHE / "metadata-model"
        self.directory.mkdir(parents=True, exist_ok=True)

    def complete(self, prompt, schema):
        key = sha256((prompt + json.dumps(schema, sort_keys=True)).encode()).hexdigest()
        path = self.directory / f"{key}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            self.name = cached.get("model", self.name)
            return cached["output"]
        started = time.perf_counter()
        output = self.inner.complete(prompt, schema)
        self.seconds += time.perf_counter() - started
        self.calls += 1
        self.name = self.inner.name
        path.write_text(json.dumps({"model": self.name, "output": output}))
        return output


def run(path, model=None):
    pages = load_pages(path)
    if not pages or not any(page.text.strip() for page in pages):
        return None, pages
    profile = extract_rule_fields(extract_metadata(classify(pages, []), pages), pages)
    stamp(profile, status="rules")
    if model:
        try:
            if extract_with_model(profile, pages, model):
                override = {"type": profile["type"], "subtype": profile.get("subtype")}
                classification = profile["classification"]
                profile = extract_rule_fields(extract_metadata(classify(pages, []), pages), pages)
                profile.update(override)
                profile["classification"] = classification
                extract_with_model(profile, pages, model, classify=False)
        except ModelError as error:
            profile["extraction"]["error"] = str(error)
    return profile, pages


def _norm(text):
    return re.sub(r"[^0-9a-z]+", " ", str(text).casefold().replace("&", " and ")).strip()


def _tokens(text):
    return set(_norm(text).split()) - {"the", "of", "and", "a", "an", "m", "s", "ltd", "anr", "ors"}


def text_match(predicted, gold):
    a, b = _norm(predicted), _norm(gold)
    if not a or not b:
        return False
    if a == b or (len(a) >= 4 and a in b) or (len(b) >= 4 and b in a):
        return True
    ta, tb = _tokens(predicted), _tokens(gold)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.6


def value_match(field, predicted, gold):
    if field == "jurisdiction":
        return isinstance(predicted, str) and str(gold).split("-")[0] == predicted.split("-")[0]
    if isinstance(gold, dict) and "amount" in gold:
        return isinstance(predicted, dict) and float(predicted.get("amount") or -1) == float(gold["amount"])
    if isinstance(gold, dict) and "unit" in gold:
        return (
            isinstance(predicted, dict)
            and predicted.get("value") == gold["value"]
            and predicted.get("unit") == gold["unit"]
        )
    if isinstance(gold, dict) and "name" in gold:
        name = predicted.get("name") if isinstance(predicted, dict) else predicted
        return text_match(name, gold["name"])
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(gold)):
        return predicted == gold
    if isinstance(predicted, dict):
        predicted = predicted.get("name") or json.dumps(predicted)
    return text_match(predicted, gold)


def score_field(key, prediction, gold):
    """(true positives, false positives, false negatives) at item level."""
    found = prediction is not None and prediction.get("status") == "found"
    predicted = prediction.get("value") if found else None
    gold_items = gold if isinstance(gold, list) else ([] if gold is None else [gold])
    pred_items = predicted if isinstance(predicted, list) else ([] if predicted is None else [predicted])
    matched, used = 0, set()
    for item in gold_items:
        for index, candidate in enumerate(pred_items):
            if index not in used and value_match(key, candidate, item):
                used.add(index)
                matched += 1
                break
    if not isinstance(gold, list) and gold is not None:
        # Single-valued: one prediction, right or wrong.
        return (1, 0, 0) if matched else ((0, 1, 1) if pred_items else (0, 0, 1))
    return matched, len(pred_items) - len(used), len(gold_items) - matched


def spans_valid(profile, pages):
    total = bad = 0
    for field in profile["metadata"].values():
        for span in field.get("sources", []):
            total += 1
            page = pages[span["page_number"] - 1]
            if page.text[span["start"] : span["end"]] != span["text"]:
                bad += 1
    return total, bad


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="all", choices=("dev", "heldout", "gujarat", "all"))
    parser.add_argument("--model")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    model = CachedModel(AnswerServiceModel(args.model)) if args.model else None

    by_split = defaultdict(lambda: {"docs": 0, "type": 0, "subtype": [0, 0], "unread": 0, "confusion": Counter()})
    fields = defaultdict(lambda: [0, 0, 0])
    types = defaultdict(lambda: [0, 0])
    span_total = span_bad = 0
    errors = []
    for split, path, gold in documents(args.split):
        profile, pages = run(path, model)
        stats = by_split[split]
        stats["docs"] += 1
        if profile is None:
            stats["unread"] += 1
            continue
        right = profile["type"] in gold["type"].split("|")
        stats["type"] += right
        types[gold["type"]][0] += 1
        types[gold["type"]][1] += right
        if not right:
            stats["confusion"][(gold["type"], profile["type"])] += 1
            errors.append(f"{split}/{path.name}: type {profile['type']} (gold {gold['type']})")
        if gold.get("subtype") and right:
            stats["subtype"][0] += 1
            stats["subtype"][1] += profile.get("subtype") == gold["subtype"]
        total, bad = spans_valid(profile, pages)
        span_total += total
        span_bad += bad
        for key, value in gold["fields"].items():
            tp, fp, fn = score_field(key, profile["metadata"].get(key), value)
            counts = fields[(split, key)]
            counts[0] += tp
            counts[1] += fp
            counts[2] += fn
            if (fp or fn) and args.verbose:
                predicted = profile["metadata"].get(key, {})
                errors.append(
                    f"{split}/{path.name}: {key} predicted {json.dumps(predicted.get('value'), ensure_ascii=False)[:120]} "
                    f"[{predicted.get('status')}/{predicted.get('method')}] gold {json.dumps(value, ensure_ascii=False)[:120]}"
                )

    lines = [f"Mode: {'rules + ' + model.name if model else 'rules only'}", ""]
    lines += [
        "| Split | Documents | Unreadable | Type accuracy | Subtype accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split, stats in by_split.items():
        read = stats["docs"] - stats["unread"]
        subtype = f"{stats['subtype'][1]}/{stats['subtype'][0]}" if stats["subtype"][0] else "–"
        lines.append(f"| {split} | {stats['docs']} | {stats['unread']} | {stats['type']}/{read} | {subtype} |")
    lines += [
        "",
        "| Split | Field | Precision | Recall | TP | FP | FN |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    totals = defaultdict(lambda: [0, 0, 0])
    for (split, key), (tp, fp, fn) in sorted(fields.items()):
        precision = f"{tp / (tp + fp):.0%}" if tp + fp else "–"
        recall = f"{tp / (tp + fn):.0%}" if tp + fn else "–"
        lines.append(f"| {split} | {key} | {precision} | {recall} | {tp} | {fp} | {fn} |")
        for index, value in enumerate((tp, fp, fn)):
            totals[split][index] += value
    lines += ["", "| Split | All fields precision | All fields recall |", "| --- | ---: | ---: |"]
    for split, (tp, fp, fn) in totals.items():
        lines.append(
            f"| {split} | {tp / max(1, tp + fp):.0%} ({tp}/{tp + fp}) | {tp / max(1, tp + fn):.0%} ({tp}/{tp + fn}) |"
        )
    lines += ["", f"Evidence spans matching page text: {span_total - span_bad}/{span_total}"]
    if model:
        lines.append(f"Model calls this run (uncached): {model.calls}, {model.seconds:.0f} s")
    lines += ["", "Type confusions:"] + [
        f"- {gold} → {pred}: {n}" for stats in by_split.values() for (gold, pred), n in stats["confusion"].items()
    ]
    report = "\n".join(lines)
    print(report)
    if args.verbose:
        print("\n".join(errors), file=sys.stderr)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
