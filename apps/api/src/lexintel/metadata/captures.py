"""First-pass pattern captures for agreements, court documents, statutes and correspondence."""

import re

from lexintel.parsing.text import DATE_TEXT, iso_date, make_field, source_span


def _capture(pages, pattern, normalize=lambda value: value.strip(), multiple=False):
    found, ambiguous = {}, []
    for page in pages:
        for match in re.finditer(pattern, page.text, re.I | re.M):
            value = normalize(match["value"])
            span = source_span(page, match.start(), match.end())
            if value is None:
                ambiguous.append(span)
            else:
                found.setdefault(value, []).append(span)
    if multiple and found:
        return make_field(list(found), [span for sources in found.values() for span in sources])
    if len(found) == 1 and not ambiguous:
        value, sources = next(iter(found.items()))
        return make_field(value, sources)
    if found or ambiguous:
        return make_field(
            sources=[span for sources in found.values() for span in sources] + ambiguous,
            status="ambiguous",
        ) | {"candidates": list(found)}
    return make_field()


def _parties(pages, pattern):
    people, sources = [], []
    seen = set()
    for page in pages:
        for match in re.finditer(pattern, page.text, re.I | re.M):
            name, role = match["name"].strip().rstrip(",."), match["role"].lower()
            key = (name.casefold(), role)
            if key in seen or not name:
                continue
            seen.add(key)
            people.append({"name": name, "role": role})
            sources.append(source_span(page, match.start(), match.end()))
    return make_field(people or None, sources)


def capture_fields(profile, pages):
    """First rule pass: pattern captures per type, filled into profile["metadata"] in place. The rules in
    metadata.rules run after it and keep a value it found unless they have a better one."""
    kind = profile["type"]
    first = pages[:3]
    fields = profile["metadata"]
    if kind in {"agreement", "amendment", "trust"}:
        fields["agreement_date"] = _capture(
            first, rf"\b(?:dated|made|entered into)(?:\s+on|\s+as of)?[ \t]+(?P<value>{DATE_TEXT})", iso_date
        )
        fields["effective_date"] = _capture(
            pages, rf"\b(?:effective(?: date)?(?:\s+(?:is|of|as of|on))?)[ \t:]+(?P<value>{DATE_TEXT})", iso_date
        )
        if fields["effective_date"]["status"] == "not_found":
            condition = _capture(
                pages,
                r"\b(?:becomes?|be|is) effective (?P<value>(?:on|upon|when) (?:the |its )?(?:date|execution|signature|signing|receipt|approval)[^\n.;]{0,90})",
            )
            if condition["status"] == "found":
                fields["effective_date"] = make_field(sources=condition["sources"], status="conditional")
        fields["governing_law"] = _capture(
            pages, r"\b(?:governed by|construed in accordance with) the laws of[ \t]+(?P<value>[^\n.;]{2,100})"
        )
        fields["forum"] = _capture(
            pages,
            r"\b(?:submit(?:s)? to|consent(?:s)? to) (?:the )?(?:exclusive )?jurisdiction of[ \t]+(?P<value>[^\n.;]{2,100})",
        )
        fields["signature_dates"] = _capture(
            pages, rf"\b(?:signed on|signature date)[ \t:]+(?P<value>{DATE_TEXT})", iso_date, multiple=True
        )
        fields["expiration_date"] = _capture(
            pages, rf"\b(?:expiration date|expires on|shall expire on)[ \t:]+(?P<value>{DATE_TEXT})", iso_date
        )
        fields["parties"] = _parties(
            first,
            r"(?:\bbetween|\band|\bby)[ \t]+(?P<name>[^\n()]{2,85}?)[, \t]+"
            r"\((?:the\s+)?[“\"]?(?P<role>client|customer|provider|supplier|seller|buyer|licensor|licensee|grantor|settlor|trustee|landlord|tenant)[”\"]?\)",
        )
        fields["defined_terms"] = _capture(
            pages,
            r"[“\"](?P<value>[^”\"\n]{2,65})[”\"][ \t]+(?:means|shall mean|has the meaning)",
            multiple=True,
        )
    if kind in {"pleading", "motion", "judgment", "transcript"}:
        fields["case_number"] = _capture(
            first,
            r"^\s*(?:Case|Docket|Civil Appeal|Criminal Appeal|Writ Petition)\s+(?:No\.?|Number)[ \t.:-]*(?P<value>[\w()./ -]+)",
            multiple=True,
        )
        fields["court"] = _capture(
            first,
            r"^\s*(?P<value>(?:IN THE )?(?:UNITED STATES|SUPREME|HIGH|DISTRICT)[ \t][^\n]{0,100}\bCOURT\b[^\n]{0,70})$",
            lambda value: re.sub(r"^IN THE\s+", "", value.strip(), flags=re.I),
        )
        jurisdiction = _capture(
            first,
            r"^[ \t]*(?P<value>(?:IN THE )?SUPREME COURT OF INDIA|UNITED STATES DISTRICT COURT)\b",
            lambda value: "IN" if "INDIA" in value.upper() else "US",
        )
        fields["jurisdiction"] = jurisdiction | {"method": "recognized_court"}
        fields["neutral_citation"] = _capture(
            first, r"(?P<value>(?:\[\d{4}\]|\b\d{4})[ \t]+(?:INSC|UKSC|EWCA Civ|HCA|SCC|NZSC)[ \t]+\d+)", multiple=True
        )
        if kind == "pleading":
            fields["patent_numbers"] = _capture(
                pages,
                r"\b(?:U\.S\.[ \t]+)?Patent[ \t]+No\.?[ \t]+(?P<value>\d[\d,]{4,14})",
                lambda value: value.replace(",", ""),
                multiple=True,
            )
        fields["parties"] = _parties(
            first,
            r"^[ \t]*(?P<name>[^\n]{2,125}?)(?:\n[ \t]*|[ .]{2,})(?P<role>plaintiffs?|defendants?|appellants?|respondents?|petitioners?)(?:[,.)\s]|$)",
        )
        date_key = {
            "pleading": "filing_date",
            "motion": "filing_date",
            "judgment": "decision_date",
            "transcript": "session_date",
        }[kind]
        date_label = {
            "pleading": "filed",
            "motion": "filed",
            "judgment": "decided|pronounced|judgment dated",
            "transcript": "date|taken on",
        }[kind]
        fields[date_key] = _capture(pages, rf"\b(?:{date_label})[ \t:]+(?P<value>{DATE_TEXT})", iso_date)
    if kind == "statute":
        fields["instrument_number"] = _capture(first, r"\b(?P<value>(?:Act|Regulation) No\.?[ \t]+\d+(?: of \d{4})?)")
        fields["enactment_date"] = _capture(
            first, rf"\b(?:enactment date|enacted on)[ \t:]+(?P<value>{DATE_TEXT})", iso_date
        )
        fields["commencement_date"] = _capture(
            pages,
            rf"\b(?:commencement date|comes into force on|enforcement date)[ \t:]+(?P<value>{DATE_TEXT})",
            iso_date,
        )
    if kind == "correspondence":
        for field, heading in (
            ("sender", "From"),
            ("recipient", "To"),
            ("sent_date", "Date|Sent"),
            ("message_id", "Message-ID"),
            ("in_reply_to", "In-Reply-To"),
        ):
            fields[field] = _capture(pages, rf"^(?:{heading}):[ \t]*(?P<value>[^\n]+)$")
    return profile
