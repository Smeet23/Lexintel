"""Detect legal structure and produce fields and chunks that point to original text."""

import re
from bisect import bisect_left, bisect_right
from collections import Counter

from lexintel.parsing.native_pdf import DOTTED_NUMBER, PARAGRAPH_NUMBER
from lexintel.parsing.text import DATE_TEXT, iso_date, source_span, text_lines

DOTTED_REFERENCE = r"\d+(?:\.\d+)*(?:\([\w]+\))*"
HEADING = re.compile(
    r"^\s*(?P<kind>article|chapter|part|section|rule|count|schedule|exhibit|annex(?:ure)?|appendix)\s+(?P<label>[A-Z0-9][\w.()-]*)(?=\s|:|$)",
    re.I,
)
ROMAN_HEADING = re.compile(r"^\s*(?P<label>[IVXLCDM]+)\.\s+[A-Z][A-Z\s&,/-]{3,}$")
SUBCLAUSE = re.compile(r"^\s*(?P<label>\([A-Za-z0-9]+\))[ \t]+(?=\S)")
REFERENCE = re.compile(
    rf"\b(?P<kind>section|clause|article|schedule|exhibit|annex(?:ure)?|appendix)\s+"
    rf"(?P<label>{DOTTED_REFERENCE}|[IVXLCDM]+|[A-Z])(?!\w)",
    re.I,
)
PAGE_MARKER = re.compile(r"^\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|\d{1,4})\s*$", re.I)
JUDGMENT_SUBPARAGRAPH = re.compile(
    r"^\s*(?:¶\s*)?(?!\d{1,2}\.\d{1,2}\.\d{4}\b)(?P<label>\d{1,4}(?:\.\d{1,3})+)\.?[ \t]+(?=\S)"
)
JUDGMENT_HEADINGS = {
    "background",
    "facts",
    "factual background",
    "submissions",
    "arguments",
    "analysis",
    "discussion",
    "findings",
    "conclusion",
    "order",
    "directions",
}
SENTENCE_END = re.compile(r"""[.!?]["”’')\]]*(?=\s+[“‘"'(]*[A-Z0-9])""")
SENTENCE_ABBREVIATION = re.compile(r"\b(?:[A-Z]|No|Nos|Ltd|Inc|Mr|Mrs|Ms|Dr|Sr|Jr|Ors|Anr|v|vs|para)\.$")
CHUNK_CHARACTERS = 1750
JUDGMENT_OVERLAP_CHARACTERS = 250


def _heading(line, kind, layout_kind):
    if match := HEADING.match(line):
        name = match["kind"].lower()
        label = match["label"].rstrip(".")
        if name in {"article", "chapter", "part", "count", "schedule", "exhibit", "annex", "annexure", "appendix"}:
            # In prose, 'Exhibit A is attached' is a reference, not a heading.
            if line.strip().isupper() or layout_kind in {"title", "section_header"}:
                return name, label, 1
        elif name in {"section", "rule"} and (
            line.strip().isupper() or layout_kind == "section_header" or "." in label
        ):
            return name, label, 2
    if match := ROMAN_HEADING.match(line):
        return "heading", match["label"], 1
    if kind in {"agreement", "amendment", "trust", "statute", "unknown"} and (match := DOTTED_NUMBER.match(line)):
        label = match["label"]
        return "clause", label, 2 + label.count(".") + label.count("(")
    if kind in {"agreement", "amendment", "trust", "statute"} and (match := SUBCLAUSE.match(line)):
        return "subclause", match["label"], None
    if kind == "judgment" and (match := JUDGMENT_SUBPARAGRAPH.match(line)):
        label = match["label"]
        return "numbered_paragraph", label, 6 + label.count(".")
    if kind in {"pleading", "motion", "judgment"} and (match := PARAGRAPH_NUMBER.match(line)):
        return "numbered_paragraph", match["label"], 6
    if kind == "judgment":
        if line.strip().casefold().rstrip(":") in JUDGMENT_HEADINGS:
            return "heading", None, 2
        return None
    if layout_kind == "section_header":
        return "heading", None, 2
    return None


def _node_kind(node_type, line, document_type):
    text = line.casefold()
    if document_type in {"pleading", "motion"}:
        if "prayer for relief" in text or "relief requested" in text:
            return "requested_relief"
        if "allegation" in text or node_type == "count":
            return "allegation"
    if document_type == "judgment":
        number = JUDGMENT_SUBPARAGRAPH.match(line) or PARAGRAPH_NUMBER.match(line)
        if number and re.match(r"in the result\b", line[number.end() :], re.I):
            return "court_disposition"
        if "submissions" in text or "arguments" in text:
            return "party_submissions"
        if text.strip() in {"order", "conclusion", "directions"}:
            return "court_disposition"
    return None


SECTION_NAME_CHARACTERS = 80
BODY_KINDS = {"clause", "subclause"}
CAPTION = re.compile(r"^(?P<caption>[^.:;\n]{2,60}?)[.:](?:\s|$)")


def _section_name(node):
    """A short name for a section, used in citations and search text.

    Numbered paragraphs, clauses and sub-clauses start with body text, so their first line is not a
    title: they get their number, plus a caption when one leads the text ("2.1 Fees. The Client ...").
    Headings keep their text, shortened if needed.
    """
    if node["kind"] == "numbered_paragraph":
        return f"Paragraph {node['label']}"
    heading = node["heading"]
    if node["kind"] in BODY_KINDS and node["label"]:
        rest = heading[heading.find(node["label"]) + len(node["label"]) :].lstrip(" .)")
        caption = CAPTION.match(rest)
        if caption and len(caption["caption"].split()) <= 6:
            return f"{node['label']} {caption['caption'].strip()}"
        return f"Clause {node['label']}"
    if len(heading) <= SECTION_NAME_CHARACTERS:
        return heading
    return heading[: SECTION_NAME_CHARACTERS - 1].rstrip() + "…"


def _chunk(pages, title, node_path, spans, *, judgment=False):
    sources = [source_span(pages[page_number - 1], start, end) for page_number, start, end in spans]
    content = "\n".join(span["text"] for span in sources)
    section_parts = []
    for node in node_path:
        if judgment and node["kind"] == "numbered_paragraph" and node["function"] == "court_disposition":
            section_parts.append("Court disposition")
        section_parts.append(_section_name(node))
    section = " > ".join(section_parts)
    return {
        "kind": node_path[-1]["kind"] if node_path else "text",
        "section_name": section or None,
        "node_id": node_path[-1]["id"] if node_path else None,
        "content": content,
        "search_text": "\n".join(x for x in (title, section, content) if x),
        "source_spans": sources,
    }


def _judgment_chunk_spans(pages, spans, *, overlap=False):
    """Split a judgment block, optionally carrying one sentence across a cut."""
    texts = [pages[page - 1].text[start:end] for page, start, end in spans]
    content = "\n".join(texts)
    if len(content) <= CHUNK_CHARACTERS:
        yield spans
        return

    starts, ends = [], []
    offset = 0
    for part in texts:
        starts.append(offset)
        offset += len(part)
        ends.append(offset)
        offset += 1
    sentence_ends = [
        match.end()
        for match in SENTENCE_END.finditer(content)
        if not SENTENCE_ABBREVIATION.search(content[max(0, match.start() - 8) : match.start() + 1])
    ]
    word_ends = [match.start() for match in re.finditer(r"\s+", content)]
    start = new_start = 0
    while new_start < len(content):
        end = min(start + CHUNK_CHARACTERS, len(content))
        if end < len(content):
            sentence = bisect_right(sentence_ends, end)
            if sentence and sentence_ends[sentence - 1] - start >= CHUNK_CHARACTERS // 2:
                end = sentence_ends[sentence - 1]
            else:
                word = bisect_right(word_ends, end)
                if word and word_ends[word - 1] > new_start:
                    end = word_ends[word - 1]
        first = bisect_right(ends, start)
        last = bisect_left(starts, end)
        yield [
            (page, source_start + max(start - starts[index], 0), source_start + min(end, ends[index]) - starts[index])
            for index, (page, source_start, _) in enumerate(spans[first:last], first)
        ]
        new_start = end
        while new_start < len(content) and content[new_start].isspace():
            new_start += 1
        next_start = new_start
        if overlap and new_start < len(content):
            sentence = bisect_left(sentence_ends, end)
            if sentence < len(sentence_ends) and sentence_ends[sentence] == end:
                previous_end = sentence_ends[sentence - 1] if sentence else 0
                sentence_start = previous_end
                while content[sentence_start].isspace():
                    sentence_start += 1
                if start <= sentence_start and new_start - sentence_start <= JUDGMENT_OVERLAP_CHARACTERS:
                    next_start = sentence_start
        start = next_start


def build_structure(pages, profile, blocks, *, judgment_overlap=True):
    kind = profile["type"]
    metadata = profile["metadata"]
    title = metadata["title"]["value"]
    judgment = kind == "judgment"
    if judgment:
        citations = metadata.get("neutral_citation", {}).get("value") or []
        title = " ".join(("Judgment", *citations))
    layout_lines = {}
    for block in blocks:
        if block["kind"] not in {"title", "section_header", "page_header", "page_footer"}:
            continue
        for src in block["sources"]:
            layout_lines[(src["page_number"], src["start"])] = block["kind"]

    nodes, stack, chunks, parts = [], [], [], []
    size = 0

    def flush():
        nonlocal size
        if parts:
            overlap = bool(judgment_overlap and stack and stack[-1]["kind"] == "numbered_paragraph")
            groups = _judgment_chunk_spans(pages, parts, overlap=overlap) if judgment else (parts,)
            chunks.extend(_chunk(pages, title, stack, spans, judgment=judgment) for spans in groups)
            parts.clear()
        size = 0

    previous_page = 0
    for page, start, end, line in text_lines(pages):
        if page.number > previous_page + 1:
            flush()
        previous_page = page.number
        offset = start + len(line) - len(line.lstrip())
        hint = layout_lines.get((page.number, offset))
        if hint in {"page_header", "page_footer"} or (page.number is not None and PAGE_MARKER.match(line)):
            continue
        detected = _heading(line, kind, hint)
        if detected:
            flush()
            node_kind, label, level = detected
            if level is None:
                ancestor = next((node for node in reversed(stack) if node["kind"] != "subclause"), None)
                level = ancestor["level"] + 1 if ancestor else 6
            while stack and (
                stack[-1]["level"] >= level
                or (
                    judgment
                    and node_kind == stack[-1]["kind"] == "numbered_paragraph"
                    and not label.startswith(f"{stack[-1]['label']}.")
                )
            ):
                stack.pop()
            node = {
                "id": len(nodes) + 1,
                "kind": node_kind,
                "label": label,
                "level": level,
                "parent_id": stack[-1]["id"] if stack else None,
                "heading": line.strip(),
                "function": _node_kind(node_kind, line, kind),
                "source": source_span(page, start, end),
            }
            nodes.append(node)
            stack.append(node)

        while not judgment and end - start > CHUNK_CHARACTERS:
            stop = page.text.rfind(" ", start, start + CHUNK_CHARACTERS)
            stop = stop if stop > start else start + CHUNK_CHARACTERS
            flush()
            parts.append((page.number, start, stop))
            flush()
            start = stop + int(page.text[stop : stop + 1] == " ")
        if end <= start:
            continue
        if not judgment and size + (end - start) + 1 > CHUNK_CHARACTERS:
            flush()
        if parts and parts[-1][0] == page.number and not page.text[parts[-1][2] : start].strip():
            size += end - parts[-1][2]
            parts[-1] = (page.number, parts[-1][1], end)
        else:
            parts.append((page.number, start, end))
            size += end - start + 1

    flush()
    return nodes, chunks


def extract_references(pages, nodes, document_type):
    key_counts = Counter(node["label"].casefold() for node in nodes if node["label"])
    targets = {node["label"].casefold(): node for node in nodes if node["label"]}
    references = []
    for page in pages:
        for match in REFERENCE.finditer(page.text):
            kind, label = match["kind"].lower(), match["label"]
            normalized = label.casefold()
            target = targets.get(normalized)
            if (
                target
                and target["source"]["page_number"] == page.number
                and not page.text[target["source"]["start"] : match.start()].strip()
                and target["source"]["start"] <= match.start() < target["source"]["end"]
                and target["heading"].casefold().startswith(match[0].casefold())
            ):
                continue
            following = page.text[match.end() : match.end() + 75]
            amendment = document_type == "amendment" and re.match(
                r"[ \t]+(?:of .{1,35} )?is[ \t]+(?:hereby[ \t]+)?(?:amended|replaced|deleted|restated)",
                following,
                re.I,
            )
            if amendment:
                action = re.search(r"\b(amended|replaced|deleted|restated)\b", amendment[0], re.I)[1].lower()
                relation = {"amended": "amends", "replaced": "replaces", "deleted": "deletes", "restated": "restates"}[
                    action
                ]
            else:
                relation = "refers_to"
            target_id = None
            if target and key_counts[normalized] == 1 and not amendment:
                equivalent = {"section": {"section", "clause"}, "article": {"article"}, "clause": {"clause"}}
                if target["kind"] in equivalent.get(kind, {kind}):
                    target_id = target["id"]
            references.append(
                {
                    "relation": relation,
                    "target_kind": kind,
                    "target_label": label,
                    "target_node_id": target_id,
                    "source": source_span(page, match.start(), match.end() + (len(amendment[0]) if amendment else 0)),
                }
            )
    if document_type == "amendment":
        title_and_date = rf"""(?P<title>[A-Z][A-Za-z' -]{{2,65}}?\b(?:Agreement|Contract))[, \t]+(?:dated|effective)(?:[ \t]+as[ \t]+of)?[ \t]+(?P<date>{DATE_TEXT})"""
        qualified = re.compile(rf"\b(?:to (?:the )?|that certain |the ){title_and_date}", re.I)
        standalone = re.compile(rf"^[ \t]*{title_and_date}", re.I | re.M)
        for page in pages[:3]:
            matches = list(qualified.finditer(page.text)) or list(standalone.finditer(page.text))
            for match in matches:
                references.append(
                    {
                        "relation": "amends_document",
                        "target_title": match["title"].strip(),
                        "target_date": iso_date(match["date"]),
                        "target_node_id": None,
                        "source": source_span(page, match.start(), match.end()),
                    }
                )
    return references
