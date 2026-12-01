"""Small helpers shared by the structure and metadata extractors: page lines, source spans, field records."""

from dataclasses import asdict


def text_lines(pages):
    """Yield (page, start, end, text) for every non-blank line, with offsets into the page text."""
    for page in pages:
        offset = 0
        for line in page.text.splitlines(keepends=True):
            end = offset + len(line.rstrip())
            if end > offset:
                yield page, offset, end, page.text[offset:end]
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
