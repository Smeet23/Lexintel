"""Find a model-supplied quote in the page text and return exact page offsets for it."""

import re

_FOLD = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "…": ".", " ": " "})


def _normalized(text):
    """Lower-cased text with whitespace collapsed and line-break hyphens removed, plus offsets back to the original."""
    out, index = [], []
    i, length = 0, len(text)
    while i < length:
        char = text[i]
        if char == "-" and i + 1 < length and text[i + 1] == "\n":
            i += 2
            continue
        if char.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                index.append(i)
            i += 1
            continue
        folded = char.translate(_FOLD).lower()
        for piece in folded:
            out.append(piece)
            index.append(i)
        i += 1
    return "".join(out), index


def _norm_quote(quote):
    return re.sub(r"\s+", " ", quote.translate(_FOLD).replace("-\n", "")).strip().lower()


class Locator:
    def __init__(self, pages):
        self.pages = pages
        self._cache = {}

    def _page(self, page):
        if page.number not in self._cache:
            self._cache[page.number] = _normalized(page.text)
        return self._cache[page.number]

    def find(self, quote, preferred_page=None):
        """(page, start, end) of the first occurrence of quote, preferring the given page; None if absent."""
        target = _norm_quote(quote or "")
        if len(target) < 2:
            return None
        order = sorted(self.pages, key=lambda page: page.number != preferred_page)
        for page in order:
            text, index = self._page(page)
            position = text.find(target)
            if position >= 0:
                return page, index[position], index[position + len(target) - 1] + 1
        if len(target) > 80:
            # Long quotes are often lightly paraphrased in the middle: accept matching ends close together.
            head, tail = target[:50], target[-35:]
            for page in order:
                text, index = self._page(page)
                start = text.find(head)
                if start < 0:
                    continue
                end = text.find(tail, start + len(head))
                if 0 <= end - start <= len(target) * 1.3:
                    return page, index[start], index[end + len(tail) - 1] + 1
        return None

    def contains(self, quote, value):
        """Whether the quote includes the value text (after the same normalization)."""
        return _norm_quote(value) in _norm_quote(quote)
