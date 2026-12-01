"""Small helpers shared by the structure and metadata extractors: page lines, source spans, field records
and the loose dates written in agreements and captions."""

import re
from dataclasses import asdict
from datetime import date, datetime


def text_lines(pages, *, trim=False):
    """Yield (page, start, end, text) for every non-blank line, with offsets into the page text.

    `trim` also drops leading whitespace, moving `start` past it.
    """
    for page in pages:
        offset = 0
        for line in page.text.splitlines(keepends=True):
            stripped = line.rstrip()
            lead = len(stripped) - len(stripped.lstrip()) if trim else 0
            if stripped.strip() if trim else stripped:
                yield page, offset + lead, offset + len(stripped), page.text[offset + lead : offset + len(stripped)]
            offset += len(line)


def source_span(page, start, end):
    return asdict(page.span(start, end))


def make_field(value=None, sources=(), method="rule", status=None):
    return {
        "value": value,
        "status": status or ("found" if value is not None else "not_found"),
        "method": method,
        "sources": list(sources),
    }


# 2024-01-31, 31/01/2024, January 31, 2024, 31 January 2024
DATE_TEXT = (
    r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]+\s+\d{4})"
)


def iso_date(raw):
    """ISO date for a DATE_TEXT match; numeric dates only when day and month cannot be confused."""
    clean = raw.replace(",", "")
    for fmt in ("%Y-%m-%d", "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(clean, fmt).date().isoformat()
        except ValueError:
            pass
    match = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", clean)
    if match:
        first, second, year = map(int, match.groups())
        if first > 12 or second > 12 or first == second:
            month, day = (second, first) if first > 12 else (first, second)
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                pass
    return None
