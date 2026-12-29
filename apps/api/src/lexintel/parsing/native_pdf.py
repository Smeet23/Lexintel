"""Read the text layer of a PDF page and preserve its source locations."""

from contextlib import closing
from dataclasses import dataclass, field
from typing import Literal

import pypdfium2 as pdfium
from pypdfium2 import raw

Rectangle = tuple[float, float, float, float]
PageStatus = Literal["text_layer", "text_layer_with_gaps", "no_text_layer"]


@dataclass(frozen=True)
class SourceSpan:
    page_number: int
    start: int
    end: int
    text: str
    rectangles: tuple[Rectangle, ...]


@dataclass(frozen=True)
class Page:
    number: int
    label: str | None
    bounds: Rectangle
    rotation: int
    status: PageStatus
    text: str
    character_boxes: tuple[Rectangle | None, ...] = field(repr=False)

    def span(self, start: int, end: int) -> SourceSpan:
        """Resolve Python character offsets to rectangles in native PDF coordinates."""
        if not 0 <= start < end <= len(self.text):
            raise ValueError("Source span must be a nonempty range within the page")

        lines = []
        line_boxes: list[Rectangle] = []
        for offset in range(start, end):
            if self.text[offset] == "\n":
                if line_boxes:
                    lines.append(enclose(line_boxes))
                    line_boxes.clear()
            elif (box := self.character_boxes[offset]) is not None:
                line_boxes.append(box)
        if line_boxes:
            lines.append(enclose(line_boxes))

        return SourceSpan(self.number, start, end, self.text[start:end], tuple(lines))


def enclose(boxes: list[Rectangle]) -> Rectangle:
    left, bottom, right, top = zip(*boxes, strict=True)
    return min(left), min(bottom), max(right), max(top)


def read_page(page: pdfium.PdfPage, number: int, label: str | None) -> Page:
    characters = []
    boxes: list[Rectangle | None] = []
    missing_geometry = False
    previous = ""
    with closing(page.get_textpage()) as text_page:
        for index in range(text_page.count_chars()):
            codepoint = raw.FPDFText_GetUnicode(text_page.raw, index)
            if not codepoint:
                if raw.FPDFText_HasUnicodeMapError(text_page.raw, index) == 1:
                    characters.append("\ufffd")
                    boxes.append(None)
                    missing_geometry = True
                continue

            char = chr(codepoint)
            if char == "\n" and previous == "\r":
                previous = char
                continue
            previous = char
            characters.append("\n" if char == "\r" else char)

            box = None
            if not char.isspace():
                try:
                    left, bottom, right, top = text_page.get_charbox(index, loose=True)
                    if right > left and top > bottom:
                        box = (left, bottom, right, top)
                except pdfium.PdfiumError:
                    pass
                missing_geometry |= box is None
            boxes.append(box)

    text = "".join(characters)
    status: PageStatus = "text_layer"
    if not text.strip():
        status = "no_text_layer"
    elif missing_geometry:
        status = "text_layer_with_gaps"
    return Page(number, label, page.get_bbox(), page.get_rotation(), status, text, tuple(boxes))


def pages_from_artifact(artifact):
    """Rebuild Page objects from a stored artifact so structure can be recomputed without re-parsing."""
    pages = []
    for page in artifact["pages"]:
        boxes = tuple(tuple(box) if box else None for box in page["character_boxes"]) or (None,) * len(page["text"])
        pages.append(
            Page(
                page["number"],
                page["label"],
                tuple(page["bounds"]),
                page["rotation"],
                page["status"],
                page["text"],
                boxes,
            )
        )
    return pages, [page["mode"] for page in artifact["pages"]]
