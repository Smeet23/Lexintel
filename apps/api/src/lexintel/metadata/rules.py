"""Deterministic field extraction for patterns that are reliable without a model.

These rules extend the capture pass in ``metadata.captures``. A rule only fills a
field when the capture pass left it missing or not found, and every value keeps the span
of text it was read from.
"""

import re

from lexintel.metadata.captures import capture_fields
from lexintel.metadata.normalize import (
    DATE_PATTERN,
    detect_language,
    find_date,
    has_number,
    jurisdiction_from,
    normalize_value,
    parse_date,
    parse_money,
)
from lexintel.metadata.registry import primary_date
from lexintel.parsing.text import make_field, source_span, text_lines

DATE = DATE_PATTERN
MONEY = r"(?:Rs\.?|₹|INR|USD|US\$|\$)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:/-|lakhs?|lacs?|crores?|million))?"
DURATION = r"(?:\d+|[a-z]+(?:-[a-z]+)?)\s*(?:\(\s*[\w-]+\s*\)\s*)?(?:calendar\s+)?(?:days?|weeks?|months?|years?)"
ROLES = (
    r"petitioners?|respondents?|appellants?|plaintiffs?|defendants?|applicants?|complainants?|accused|"
    r"opponents?|opposite\s+part(?:y|ies)|claimants?|non-applicants?|appellee|respondent-state"
)
COURT_LINE = re.compile(
    r"^\s*(?:IN\s+THE\s+|BEFORE\s+THE\s+)?(?P<value>(?:SUPREME COURT OF (?:INDIA|THE UNITED STATES)"
    r"|(?:THE\s+)?HIGH COURT OF [A-Z][A-Z ,&]+?(?:\s+AT\s+[A-Z][A-Z ]+)?"
    r"|UNITED STATES (?:DISTRICT )?COURT[^\n]{0,80}|(?:COURT OF (?:THE )?)?(?:PRINCIPAL\s+|ADDITIONAL\s+|CHIEF\s+)*"
    r"(?:CIVIL JUDGE|DISTRICT JUDGE|SESSIONS JUDGE|JUDICIAL MAGISTRATE|METROPOLITAN MAGISTRATE|DISTRICT COURT|CITY CIVIL COURT|SMALL CAUSES COURT)[^\n]{0,80}"
    r"|(?:DISTRICT|STATE|NATIONAL) CONSUMER DISPUTES REDRESSAL (?:COMMISSION|FORUM)[^\n]{0,60}"
    r"|[A-Z ]{0,40}TRIBUNAL[^\n]{0,60}))\s*[,.]?\s*$",
    re.I | re.M,
)
CASE_LINE = re.compile(
    r"^\s*(?:R/)?(?P<value>(?:[A-Z][A-Za-z.&()/'\- ]{0,70}?\s)?"
    r"(?:APPEAL|PETITION|APPLICATION|SUIT|CASE|COMPLAINT|REVISION|REFERENCE|W\.?\s?P\.?|S\.?L\.?P\.?|O\.?S\.?|C\.?S\.?|DOCKET|I\.?A\.?)"
    r"(?:\s*\([A-Za-z.\s/]+\))?\s*No(?:s|\(s\))?\.?\s*[:.]?\s*\d[\w/().-]*(?:\s*(?:,|&|and)\s*\d[\w/().-]*)*"
    r"(?:\s+(?:of|OF)\s+\d{4}|/\d{4})?)\s*$",
    re.M,
)
ADDRESS = re.compile(
    r"\b\d{3}\s?\d{3}\b|\b(?:road|marg|nagar|street|lane|colony|society|floor|flat|sector|plot|"
    r"r/o|residing|resident|aged|district|taluka|tal\.|dist\.|pin)\b|^(?:through|represented by)\b",
    re.I,
)
US_DOCKET = re.compile(r"^\s*(?P<value>No\.\s+\d{1,2}-\d{1,6}|Case No\.?\s*[\w:.-]+)\s*$", re.M)
STATUTE = re.compile(
    r"\b(?:(?:Section|Sections|Sec\.|S\.|u/s\.?|Article|Articles|Order|Rule|Rules)\s+[\dA-Z()]+[A-Z]?"
    r"(?:(?:\s*,\s*|\s+(?:and|&|to|read with|r/w)\s+)(?:Section\s+|Article\s+)?[\dA-Z()]+)*\s+of\s+)?"
    r"(?:the\s+)?(?P<act>[A-Z][\w.'&/-]*(?:\s+(?:[A-Z(][\w.'()&/-]*|of|the|and|for|in|on|to|&)){0,12}?\s+(?:Act|Code|Rules|Regulations)(?P<year>,?\s+\d{4})?|Constitution of India)\b"
)


def _found(field):
    return field is not None and field.get("status") == "found"


def _set(fields, key, value):
    """Fill a field unless an earlier extractor already found it."""
    if not _found(fields.get(key)) and value is not None and value.get("status") != "not_found":
        fields[key] = value


def _first(pages, pattern, convert=lambda raw: re.sub(r"\s+", " ", raw).strip(" ,;:."), flags=re.I | re.M):
    for page in pages:
        for match in re.finditer(pattern, page.text, flags):
            raw = match["value"]
            value = convert(raw) if raw else None
            if value:
                return make_field(value, [source_span(page, match.start(), match.end())]) | {"raw": raw.strip()}
    return None


def _all(
    pages,
    pattern,
    convert=lambda raw: re.sub(r"\s+", " ", raw).strip(" ,;:."),
    flags=re.I | re.M,
    limit=40,
    key=lambda value: value.casefold(),
):
    values, sources, seen = [], [], set()
    for page in pages:
        for match in re.finditer(pattern, page.text, flags):
            value = convert(match["value"])
            if not value or key(value) in seen:
                continue
            seen.add(key(value))
            values.append(value)
            sources.append(source_span(page, match.start(), match.end()))
            if len(values) >= limit:
                return make_field(values, sources)
    return make_field(values, sources) if values else None


def _opening(pages):
    return pages[:2]


def _closing(pages):
    return pages[-2:] if len(pages) > 2 else pages


def _date(day_first):
    return lambda raw: parse_date(raw, day_first=day_first)


def _clean_name(raw):
    name = re.sub(r"\s+", " ", raw).strip(" ,;:.()[]")
    name = re.sub(
        r"^(?:HON'?BLE\s+)?(?:THE\s+)?(?:(?:CHIEF\s+)?JUSTICE|MR\.?|MS\.?|MRS\.?|DR\.?)\s+", "", name, flags=re.I
    )
    return name if 2 < len(name) <= 70 and not re.search(r"\d", name) else None


def _court_fields(fields, pages, day_first):
    first = _opening(pages)
    _set(fields, "court", _first(first, COURT_LINE.pattern, lambda raw: re.sub(r"\s+", " ", raw).strip(" ,.")))
    numbers = _all(
        first,
        CASE_LINE.pattern,
        lambda raw: re.sub(r"\s+", " ", raw).strip(" ,;:.") if has_number(raw) else None,
        flags=re.I | re.M,
        limit=8,
        key=lambda value: re.sub(r"\W", "", value).casefold(),
    )
    if numbers is None:
        numbers = _all(first, US_DOCKET.pattern, flags=re.M, limit=4)
    # Replace the legacy capture, which also accepts captions whose number is left blank.
    fields["case_number"] = numbers or make_field()
    # The legacy party pattern also matches sentences ending in a role word; the caption reader replaces it.
    fields["parties"] = _court_parties(first) or make_field()


def _court_parties(pages):
    pattern = re.compile(
        rf"^[ \t]*(?:\d+\.\s*)?(?P<name>[A-Z][^\n]{{1,120}}?)(?P<sep>[ \t]*[.…_\-]+[ \t]*|[ \t]{{3,}}|,[ \t]+|,?[ \t]*\n[ \t]*[.…]*[ \t]*)"
        rf"(?P<role>{ROLES})(?:\s*(?:\(s\)|no\.?\s*\d+|\d+))?[ \t]*[,.;:)]*[ \t]*$",
        re.I | re.M,
    )
    people, sources, seen = [], [], set()
    for page in pages[:1]:
        limit = len(page.text)
        title = re.search(
            r"^\s*(?:J\s*U\s*D\s*G\s*E?\s*M\s*E\s*N\s*T|O\s*R\s*D\s*E\s*R|(?:COMMON |ORAL )?(?:JUDGMENT|ORDER))\s*$",
            page.text,
            re.M,
        )
        if title:
            limit = title.start()
        for match in pattern.finditer(page.text, 0, limit):
            name = re.sub(r"\s+", " ", match["name"]).strip(" ,.:;…")
            if ADDRESS.search(name):
                continue
            letters = [c for c in name if c.isalpha()]
            leader = bool(re.search(r"[.…_]", match["sep"]))
            if not letters or (sum(c.isupper() for c in letters) / len(letters) < 0.6 and not leader):
                continue
            start = match.start("name")
            previous = page.text.rfind("\n", 0, max(0, start - 1))
            prior = page.text[previous + 1 : start].strip()
            if prior and prior.isupper() and re.search(r"\b(?:THE|OF|AND|BY|&|FOR)$|,$", prior) and len(prior) < 80:
                name = f"{prior.rstrip(',')} {name}"
            name = re.sub(r"^(?:versus|vs\.?|v\.)\s+", "", name, flags=re.I)
            if not name or re.fullmatch(r"(?:versus|vs\.?|v\.|and|with|between)", name, re.I) or len(name) > 110:
                continue
            role = re.sub(r"\s+", " ", match["role"].lower())
            role = re.sub(r"s$", "", role) if role not in {"accused"} else role
            role = "opposite_party" if role.startswith("opposite") else role
            key = (name.casefold(), role)
            if key in seen:
                continue
            seen.add(key)
            people.append({"name": name, "role": role})
            sources.append(source_span(page, match.start("name"), match.end("role")))
    return make_field(people, sources) if people else None


def _judges(pages):
    opening = "\n".join(page.text for page in _opening(pages))
    names, sources, seen = [], [], set()
    coram = re.search(r"^\s*(?:CORAM|BEFORE)\s*:?(?P<body>(?:[^\n]*\n?){1,6})", opening, re.I | re.M)
    candidates = []
    if coram:
        for match in re.finditer(r"JUSTICE\s+(?P<value>[A-Z][A-Za-z.]*(?:\s+[A-Z][A-Za-z.]*){0,5})", coram["body"]):
            candidates.append(match["value"])
    for page in _closing(pages):
        for match in re.finditer(
            r"[.…]{4,}\s*,?\s*(?:C\.?\s?J\.?\s?I?\.?|J\.?)\s*\n\s*[\[(]?\s*(?P<value>[A-Z][A-Z.\s]{2,48}?)\s*[\])]?\s*$",
            page.text,
            re.M,
        ):
            candidates.append(match["value"])
    for raw in candidates:
        name = _clean_name(raw)
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            names.append(name)
    if not names:
        return None
    for page in pages:
        for name in names:
            index = page.text.find(name)
            if index >= 0:
                sources.append(source_span(page, index, index + len(name)))
    return make_field(names, sources[: len(names)]) if sources else None


def _disposition(pages):
    pattern = (
        r"\b(?P<what>appeals?|petitions?|applications?|suits?|revisions?|complaints?|writ petitions?|special leave petitions?)\b"
        r"[^.\n]{0,60}?\b(?:is|are|stands?|stand|be|shall stand)\s+(?:hereby\s+|accordingly\s+|partly\s+|partially\s+)*"
        r"(?P<value>allowed in part|partly allowed|partially allowed|allowed|dismissed|disposed of|rejected|remanded|quashed)"
    )
    hits = []
    for page in _closing(pages):
        for match in re.finditer(pattern, page.text, re.I):
            word = match["value"].lower()
            if match["what"].lower().startswith("application") and re.search(
                r"(?:pending|interlocutory|miscellaneous)\s+(?:interlocutory\s+)?applications?",
                page.text[max(0, match.start() - 40) : match.end()],
                re.I,
            ):
                continue
            text = page.text[max(0, match.start() - 20) : match.end()].lower()
            label = (
                "partly_allowed"
                if "part" in word or "partly" in text or "partially" in text
                else "allowed"
                if word in {"allowed", "quashed"}
                else "dismissed"
                if word in {"dismissed", "rejected"}
                else "disposed"
                if word.startswith("disposed")
                else "remanded"
            )
            hits.append((label, source_span(page, match.start(), match.end())))
    labels = {label for label, _ in hits}
    if len(labels) == 1:
        return make_field(hits[-1][0], [hits[-1][1]])
    if len(labels) > 1:
        return make_field(sources=[span for _, span in hits], status="ambiguous") | {"candidates": sorted(labels)}
    return None


def _relief(pages):
    for page in _closing(pages) if len(pages) > 1 else pages:
        heading = re.search(
            r"^\s*(?:PRAYER(?:S| FOR RELIEF)?|RELIEFS? (?:SOUGHT|CLAIMED)|WHEREFORE)\b[^\n]*$", page.text, re.I | re.M
        )
        if not heading:
            continue
        window_end = min(len(page.text), heading.end() + 5000)
        stop = re.search(
            r"^\s*(?:AND FOR THIS ACT|PLACE\s*:|DATE[D]?\s*:|VERIFICATION|DEMAND FOR JURY|Respectfully submitted)",
            page.text[heading.end() : window_end],
            re.I | re.M,
        )
        end = heading.end() + stop.start() if stop else window_end
        items, sources = [], []
        markers = list(
            re.finditer(
                r"^\s*\(?(?:[a-z]{1,2}|[ivx]{1,4}|[A-H]|\d{1,2})[.)]\s+(?=\S)", page.text[heading.end() : end], re.M
            )
        )
        for index, marker in enumerate(markers):
            start = heading.end() + marker.end()
            stop_at = heading.end() + markers[index + 1].start() if index + 1 < len(markers) else end
            text = page.text[start:stop_at].strip()
            if len(text) < 8:
                continue
            first_sentence = re.split(
                r"(?<!\bRs)(?<!\bNo)(?<!\bDr)(?<!\bMr)(?<!\bSmt)(?<![A-Z])(?<=[;.])\s(?=[A-Z(])|;\s", text, maxsplit=1
            )[0][:240].strip()
            items.append(re.sub(r"\s+", " ", first_sentence).strip(" ;"))
            local = page.text.find(first_sentence[:40], start)
            sources.append(source_span(page, local, local + min(len(first_sentence), stop_at - local)))
        if items:
            return make_field(items, sources)
    return None


def _statutes(pages):
    def convert(raw):
        return re.sub(r"\s+", " ", raw).strip(" ,.;")

    found = {}
    for page in pages:
        for match in STATUTE.finditer(page.text):
            act = convert(match["act"])
            provision = match.group().strip() != match["act"].strip() and not match.group().lower().lstrip().startswith(
                "the "
            )
            if len(act.split()) < 2 or re.match(r"(?:The\s+)?(?:said|this|that|such|same|present)\b", act, re.I):
                continue
            if not match["year"] and act != "Constitution of India" and not provision:
                continue
            key = re.sub(r"^the\s+", "", act, flags=re.I).casefold()
            found.setdefault(key, (convert(match.group()), source_span(page, match.start(), match.end())))
            if len(found) >= 25:
                break
    if not found:
        return None
    return make_field([value for value, _ in found.values()], [span for _, span in found.values()])


def _jurisdiction(fields, pages):
    if _found(fields.get("jurisdiction")):
        return
    for key in ("court", "issuing_authority", "department", "governing_law"):
        field = fields.get(key)
        if _found(field) and isinstance(field["value"], str) and (code := jurisdiction_from(field["value"])):
            fields["jurisdiction"] = make_field(code, field["sources"], method="derived")
            return
    for page, start, end, line in list(text_lines(_opening(pages)))[:40]:
        if re.search(r"\b(?:HIGH COURT|SUPREME COURT|GOVERNMENT OF|STATE OF|DISTRICT COURT)\b", line, re.I) and (
            code := jurisdiction_from(line)
        ):
            fields["jurisdiction"] = make_field(code, [source_span(page, start, end)], method="derived")
            return


def is_indian(pages):
    sample = "\n".join(page.text for page in pages[:3])
    return bool(
        re.search(r"₹|\bRs\.|\bIndia\b|\bHigh Court\b|\bGujarat\b|\bAdvocate\b|\bLakhs?\b|\bS/o\b", sample, re.I)
    )


def extract_rule_fields(profile, pages):
    """Add type-specific rule values to a classified profile in place: the capture pass, then these rules."""
    capture_fields(profile, pages)
    kind, subtype, fields = profile["type"], profile.get("subtype"), profile["metadata"]
    day_first = True if is_indian(pages) else None
    to_date = _date(day_first)
    if kind in {"judgment", "pleading", "motion", "affidavit", "transcript"}:
        _court_fields(fields, pages, day_first)
    if kind in {"judgment", "pleading", "motion"}:
        _cause_title(fields)
    if kind == "judgment":
        _set(fields, "judges", _judges(pages))
        labelled = (
            rf"\b(?:pronounced|delivered|decided|date of (?:decision|judgment|pronouncement|order))"
            rf"(?:\s+on)?\s*[:\-]?\s*(?:the\s+)?(?P<value>{DATE})"
        )
        decided = (
            _first(
                _closing(pages),
                rf"^\s*(?:NEW DELHI|[A-Z][A-Za-z]{{2,}})\s*[;,.]?\s*\n\s*(?:Dated?\s*:?\s*)?(?P<value>{DATE})\.?\s*$",
                to_date,
            )
            or _first(_opening(pages), labelled, to_date)
            or _first(_opening(pages), rf"^\s*(?:Date|Dated)\s*[:\-]\s*(?P<value>{DATE})\s*$", to_date)
            or _first(_closing(pages), labelled, to_date)
        )
        if decided:
            fields["decision_date"] = decided
        _set(fields, "disposition", _disposition(pages))
        _set(fields, "statutes_cited", _statutes(pages))
        if _found(fields.get("court")):
            _set(
                fields,
                "issuing_authority",
                make_field(fields["court"]["value"], fields["court"]["sources"], method="derived"),
            )
    if kind in {"pleading", "motion"}:
        filed = rf"^\s*(?:Filed on|Date of filing|Dated this|Dated|Date|DATED)\s*[:\-]?\s*(?:the\s+)?(?:this\s+)?(?P<value>{DATE})"
        if not _found(fields.get("filing_date")):
            fields.pop("filing_date", None)
        _set(fields, "filing_date", _first(_closing(pages), filed, to_date))
        _set(fields, "relief_sought", _relief(pages))
        _set(
            fields,
            "annexures",
            _all(
                pages,
                r"\b(?P<value>ANNEXURE[\s-]*(?:[A-Z]{1,2}[\s/-]*)?\d{1,3}[A-Z]?|ANNEXURE[\s-]+[A-Z]{1,3})\b",
                lambda raw: re.sub(r"\s+", " ", raw.title()).replace(" - ", "-"),
                key=lambda value: re.sub(r"\W", "", value).casefold(),
            ),
        )
        _set(fields, "statutes_cited", _statutes(pages))
    if kind == "affidavit":
        _set(
            fields,
            "deponent",
            _first(
                _opening(pages),
                r"\bI,?\s+(?P<value>(?:Mr\.?|Mrs\.?|Ms\.?|Shri|Smt\.?|Dr\.?)?\s*[A-Z][A-Za-z.' ]{2,60}?)\s*,\s*(?:aged|age|son of|daughter of|wife of|S/o|D/o|W/o|adult|Indian|residing|having|the)\b",
                _clean_name,
            ),
        )
        when = rf"\b(?:solemnly\s+)?(?:affirmed|sworn|verified|signed)\b[^.\n]{{0,80}}?\b(?:on|this|dated)\s+(?:this\s+)?(?:the\s+)?(?P<value>{DATE})"
        _set(fields, "execution_date", _first(pages, when, to_date))
        _set(
            fields,
            "execution_date",
            _first(_closing(pages), rf"^\s*(?:Date|Dated)\s*[:\-]?\s*(?P<value>{DATE})", to_date),
        )
        _set(
            fields,
            "execution_place",
            _first(pages, r"\b(?:affirmed|sworn|verified)\s+at\s+(?P<value>[A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)\b"),
        )
        _set(
            fields,
            "execution_place",
            _first(_closing(pages), r"^\s*Place\s*[:\-]\s*(?P<value>[A-Z][A-Za-z ]{2,30}?)\s*$"),
        )
        _set(
            fields,
            "exhibits",
            _all(
                pages,
                r"\b(?P<value>(?:EXHIBIT|ANNEXURE)[\s-]*[A-Z]{0,2}[\s/-]*\d{0,3}[A-Z]?)\b(?<=\w)",
                lambda raw: re.sub(r"\s+", " ", raw.title()) if re.search(r"[\dA-Z]$", raw) and len(raw) > 8 else None,
                key=lambda value: re.sub(r"\W", "", value).casefold(),
            ),
        )
    if kind in {"agreement", "amendment", "trust"}:
        made = rf"\b(?:made|executed|entered into|signed)\b[^.\n]{{0,60}}?\b(?:on|this|dated|as of)\s+(?:this\s+)?(?:the\s+)?(?P<value>{DATE})"
        if fields.get("agreement_date", {}).get("status") in {None, "not_found"}:
            fields.pop("agreement_date", None)
            _set(fields, "agreement_date", _first(_opening(pages), made, to_date))
        _set(
            fields,
            "term",
            _first(
                pages,
                rf"\b(?:for a (?:period|term) of|term of (?:this (?:agreement|lease|licen[cs]e) )?(?:shall be|is)?|period of)\s+(?P<value>{DURATION})",
                lambda raw: normalize_value("duration", raw),
            ),
        )
        if subtype == "lease":
            _set(
                fields,
                "rent",
                _first(
                    pages,
                    rf"\b(?:monthly\s+)?(?:rent|licen[cs]e fee|compensation)\b[^.\n]{{0,80}}?(?P<value>{MONEY})",
                    parse_money,
                ),
            )
            _set(
                fields, "security_deposit", _first(pages, rf"\bdeposit\b[^.\n]{{0,80}}?(?P<value>{MONEY})", parse_money)
            )
            _set(
                fields,
                "lock_in_period",
                _first(
                    pages,
                    rf"\block[- ]in(?:\s+period)?\b[^.\n]{{0,40}}?(?P<value>{DURATION})",
                    lambda raw: normalize_value("duration", raw),
                ),
            )
        if subtype == "employment":
            _set(
                fields,
                "compensation",
                _first(
                    pages,
                    rf"\b(?:CTC|cost to company|salary|remuneration|compensation)\b[^.\n]{{0,80}}?(?P<value>{MONEY})",
                    parse_money,
                ),
            )
            _set(
                fields,
                "notice_period",
                _first(
                    pages,
                    rf"\bnotice(?:\s+period)?\s+of\s+(?:at least\s+)?(?P<value>{DURATION})",
                    lambda raw: normalize_value("duration", raw),
                ),
            )
            _set(
                fields,
                "designation",
                _first(
                    pages,
                    r"\b(?:designation|position|post|role)\s+(?:of|as)?\s*[:\-]?\s*[\"“']?(?P<value>[A-Z][A-Za-z&/ -]{2,50}?)[\"”']?(?:[,.\n]|\s+(?:in|at|with|on)\b)",
                ),
            )
        if subtype == "loan":
            _set(
                fields,
                "principal",
                _first(
                    pages,
                    rf"\b(?:loan|principal|facility)(?:\s+amount)?\s+(?:of|amounting to|for)\s+(?P<value>{MONEY})",
                    parse_money,
                ),
            )
            _set(
                fields,
                "interest_rate",
                _first(
                    pages,
                    r"\binterest\b[^.\n]{0,60}?(?P<value>\d+(?:\.\d+)?\s*%(?:\s*(?:per annum|p\.\s?a\.|per year|per month))?)",
                ),
            )
        if subtype == "nda":
            _set(
                fields,
                "confidentiality_period",
                _first(
                    pages,
                    rf"\bconfidential\w*\b[^.]{{0,160}}?\b(?:period of|for)\s+(?P<value>{DURATION})",
                    lambda raw: normalize_value("duration", raw),
                    flags=re.I,
                ),
            )
    if kind == "statute":
        title = (
            r"\b(?:This Act|These (?:rules|regulations))\s+may\s+be\s+called\s+(?:the\s+)?(?P<value>[^\n]{4,160}?\d{4})"
        )
        _set(fields, "short_title", _first(pages[:4], title, flags=re.I | re.S))
        _set(
            fields,
            "act_number",
            _first(_opening(pages), r"\b(?P<value>(?:GUJARAT |BOMBAY |CENTRAL )?ACT NO\.?\s*[A-Z0-9]+\s+OF\s+\d{4})\b"),
        )
        for source in ("short_title", "act_number", "title"):
            field = fields.get(source)
            if (
                _found(field)
                and isinstance(field["value"], str)
                and (year := re.search(r"\b(1[89]\d\d|20\d\d)\b", field["value"]))
            ):
                _set(fields, "act_year", make_field(year[1], field["sources"], method="derived"))
                break
        assent = rf"\bassent of the (?:Governor|President)\b[^\]\n]{{0,60}}?\b(?:on\s+)?(?:the\s+)?(?P<value>{DATE})"
        _set(fields, "enactment_date", _first(_opening(pages), assent, to_date))
        _set(fields, "enactment_date", _first(_opening(pages), rf"^\s*\[\s*(?P<value>{DATE})\s*\]\s*\.?\s*$", to_date))
        _set(
            fields,
            "commencement_date",
            _first(pages[:4], rf"\b(?:shall )?come into force on\s+(?:the\s+)?(?P<value>{DATE})", to_date),
        )
        _set(
            fields,
            "territorial_extent",
            _first(pages[:4], r"\b(?:It|They|These rules) extends? to\s+(?P<value>[^.\n]{3,80})"),
        )
    if kind == "notification":
        _set(
            fields,
            "notification_number",
            _first(
                _opening(pages),
                r"^\s*(?:NOTIFICATION\s+|CIRCULAR\s+|RESOLUTION\s+)?No(?:\.|\s*:|\s+(?=[A-Z0-9]))\s*[:.\-]?\s*(?P<value>(?!.*\bAct\b)[A-Z0-9][\w./()\-: ]{3,90}?)\s*$",
            ),
        )
        _set(
            fields,
            "department",
            _first(
                _opening(pages),
                r"^\s*(?P<value>[A-Z][A-Za-z &,]{2,70}?\s(?:Department|DEPARTMENT)|(?:Ministry|MINISTRY) of [A-Za-z ,&]{3,60})\s*[.,]?\s*$",
            ),
        )
        dated = rf"^\s*(?:Dated?|Date)\s*[:.,\-]?\s*(?:the\s+)?(?P<value>{DATE})|\b(?:Sachivalaya|Gandhinagar|New Delhi)\s*,?\s*(?:dated\s+)?(?:the\s+)?(?P<value2>{DATE})"
        hit = _first(_opening(pages), dated.replace("(?P<value2>", "(?:"), to_date) or _first(
            _opening(pages),
            rf"\b(?:Sachivalaya|Gandhinagar|New Delhi)\s*,?\s*(?:dated\s+)?(?:the\s+)?(?P<value>{DATE})",
            to_date,
        )
        _set(fields, "notification_date", hit)
        _set(
            fields,
            "effective_date",
            _first(
                pages,
                rf"\b(?:shall come into force|with effect from|w\.e\.f\.?)\s*(?:on|from)?\s*(?:the\s+)?(?P<value>{DATE})",
                to_date,
            ),
        )
        powers = r"\bpowers conferred (?:by|under)\s+(?P<value>(?:sub-section|section|clause|rule|article)s?\b[^;]{1,120}?)\s+of\s+the\s+[A-Z]"
        _set(fields, "enabling_provisions", _all(pages[:3], powers, flags=re.I | re.S, limit=6))
        _set(
            fields,
            "parent_act",
            _first(
                pages[:3],
                r"\bpowers conferred (?:by|under)\s+[^;]{0,160}?\bof\s+the\s+(?P<value>[A-Z][\w ,()'&.-]{3,140}?\b(?:Act|Code|Ordinance)\b,?\s*(?:\(\s*[\w. ]+\s*\)\s*,?\s*)?\d{4})",
                flags=re.S,
            ),
        )
        _set(fields, "subject", _first(_opening(pages), r"^\s*Sub(?:ject)?\s*[:.\-]\s*(?P<value>\S[^\n]{3,200})$"))
        _set(
            fields,
            "issuing_authority",
            _first(
                _opening(pages),
                r"^\s*(?P<value>GOVERNMENT OF [A-Z][A-Z ]{2,30}?|Government of [A-Z][a-z]+(?: [A-Z][a-z]+)?)\s*[,.]?\s*$",
            ),
        )
        if _found(fields.get("notification_number")):
            number = fields["notification_number"]
            _set(fields, "document_identifiers", make_field([number["value"]], number["sources"], method="derived"))
    if kind == "legal_notice":
        _set(
            fields,
            "notice_date",
            _first(
                _opening(pages),
                rf"^\s*(?:Date|Dated|Dt\.?)\s*[:.\-]?\s*(?P<value>{DATE})|^\s*(?P<value2>{DATE})\s*$".replace(
                    "(?P<value2>", "(?:"
                ),
                to_date,
            )
            or _first(_opening(pages), rf"^\s*(?P<value>{DATE})\s*\.?\s*$", to_date),
        )
        _set(
            fields, "subject", _first(_opening(pages), r"^\s*(?:Sub(?:ject)?|Re)\s*[:.\-]\s*(?P<value>\S[^\n]{3,220})$")
        )
        _set(fields, "recipient", _recipient(pages))
        _set(
            fields,
            "on_behalf_of",
            _first(
                pages[:2],
                r"\bmy clients?,?\s+(?:namely\s+)?(?P<value>(?:Mr\.?|Mrs\.?|Ms\.?|M/s\.?|Shri|Smt\.?|Dr\.?)\s*[A-Z][^,\n(]{2,70}?)\s*(?:,|\(|having|residing|aged|who|\n)",
                lambda raw: re.sub(r"\s+", " ", raw).strip(" ,."),
            ),
        )
        _set(
            fields,
            "sender",
            _first(
                pages,
                r"^\s*(?P<value>(?:Adv\.?|Advocate)\s+[A-Z][A-Za-z. ]{2,50}?|[A-Z][A-Za-z. ]{2,50}?,?\s+(?:Advocate|Attorney|Solicitor)s?(?:\s*&\s*\w+)?)\s*$",
            ),
        )
        _set(
            fields,
            "amount_demanded",
            _first(
                pages,
                rf"\b(?:pay|repay|payment of)\b[^.\n]{{0,60}}?\b(?:sum|amount)\s+of\s+(?P<value>{MONEY})",
                parse_money,
            )
            or _first(pages, rf"\b(?:sum|amount)\s+of\s+(?P<value>{MONEY})", parse_money),
        )
        _set(
            fields,
            "response_deadline",
            _first(
                pages,
                rf"\bwithin\s+(?P<value>{DURATION}(?:\s+(?:of|from)\s+(?:the\s+)?(?:receipt|service|date)[^.,;\n]{{0,40}})?)",
            ),
        )
        _set(fields, "statutes_cited", _statutes(pages))
        if _found(fields.get("sender")):
            _set(
                fields,
                "issuing_authority",
                make_field(fields["sender"]["value"], fields["sender"]["sources"], method="derived"),
            )
    if kind == "correspondence":
        _set(
            fields, "subject", _first(_opening(pages), r"^\s*(?:Subject|Sub|Re)\s*[:.\-]\s*(?P<value>\S[^\n]{2,200})$")
        )
        sent = fields.get("sent_date")
        if (
            _found(sent)
            and isinstance(sent["value"], str)
            and (iso := parse_date(sent["value"], day_first=day_first) or _embedded_date(sent["value"], day_first))
        ):
            fields["sent_date"] = sent | {"raw": sent["value"], "value": iso}
    if kind == "judgment" and _found(fields.get("neutral_citation")):
        _set(
            fields,
            "document_identifiers",
            make_field(
                list(fields["neutral_citation"]["value"]), fields["neutral_citation"]["sources"], method="derived"
            ),
        )
    if kind == "statute" and _found(fields.get("act_number")):
        _set(
            fields,
            "document_identifiers",
            make_field([fields["act_number"]["value"]], fields["act_number"]["sources"], method="derived"),
        )
    _jurisdiction(fields, pages)
    language = detect_language("\n".join(page.text for page in pages[:5]))
    if language and not _found(fields.get("language")):
        fields["language"] = make_field(language, method="detected")
    derive_document_date(profile)
    return profile


FIRST_SIDE = {"petitioner", "appellant", "plaintiff", "applicant", "complainant", "claimant"}
GENERIC_HEADING = re.compile(r"^(?:CAV|COMMON|ORAL|FINAL|INTERIM)?(?:JUDGMENT|ORDER|JUDGMENTANDORDER)$")


def _cause_title(fields):
    """Name a court document by its parties when its printed title is only a heading like 'JUDGMENT'."""
    title, parties = fields.get("title"), fields.get("parties")
    if not _found(parties) or (
        _found(title) and not GENERIC_HEADING.match(re.sub(r"[^A-Z]", "", str(title["value"]).upper()))
    ):
        return
    first = [p for p in parties["value"] if p["role"] in FIRST_SIDE]
    second = [p for p in parties["value"] if p["role"] not in FIRST_SIDE]
    if first and second:
        name = f"{first[0]['name']} v. {second[0]['name']}"
        fields["title"] = make_field(
            name, parties["sources"][:1] + parties["sources"][len(first) : len(first) + 1], method="derived"
        ) | ({"heading": title["value"]} if _found(title) else {})
        _set(fields, "case_title", make_field(name, fields["title"]["sources"], method="derived"))


def _embedded_date(text, day_first):

    return find_date(text, day_first=day_first)


def _recipient(pages):
    for page in _opening(pages):
        match = re.search(r"^\s*To,?\s*\n(?:\s*\n)?\s*(?P<value>[^\n]{3,100})$", page.text, re.M)
        if match:
            value = re.sub(r"\s+", " ", match["value"]).strip(" ,.")
            return make_field(value, [source_span(page, match.start("value"), match.end("value"))])
    return None


def derive_document_date(profile):
    """Copy the type's main date into the common document_date field."""
    key = primary_date(profile["type"])
    fields = profile["metadata"]
    source = fields.get(key) if key else None
    if source and source.get("status") == "found" and isinstance(source.get("value"), str):
        fields["document_date"] = make_field(source["value"], source["sources"], method="derived") | {
            "derived_from": key
        }
    elif "document_date" in fields and fields["document_date"].get("derived_from"):
        fields.pop("document_date")
