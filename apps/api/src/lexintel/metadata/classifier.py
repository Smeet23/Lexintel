"""Score-based document type classification from titles, captions and characteristic wording.

Every signal that fires adds weight to a type and records the matched text as evidence.
The highest score wins when it is clearly ahead; otherwise the result is marked uncertain so
the worker can ask the model, and a weak score falls back to ``unknown``.
"""

import re
from dataclasses import asdict, dataclass

from lexintel.metadata.registry import TYPES
from lexintel.parsing.text import make_field, source_span, text_lines

OPENING_LINES = 80
TOP_LINES = 25
COURT_WEIGHTS = {"judgment": 2, "pleading": 2, "motion": 2, "affidavit": 1, "transcript": 1}
# A specific title (trust deed, addendum) outranks the general agreement wording it shares.
SPECIALIZATIONS = {"agreement": ("amendment", "trust")}
TITLE_MAX_WORDS = 16
CONFIDENT_SCORE = 4
CONFIDENT_MARGIN = 2
MINIMUM_SCORE = 3


@dataclass(frozen=True)
class Signal:
    type: str
    pattern: re.Pattern
    weight: int
    zone: str  # title: a short heading line near the top; opening: first lines; body: whole document
    subtype: str | None = None


def _s(kind, pattern, weight, zone, subtype=None, flags=re.I):
    return Signal(kind, re.compile(pattern, flags), weight, zone, subtype)


AMENDMENT_TITLE = (
    r"^(?:(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|\d+(?:ST|ND|RD|TH)?)\s+)?(?:AMENDMENT|ADDENDUM)\b"
    r"|^AMENDED AND RESTATED\b|^SUPPLEMENTA(?:L|RY) AGREEMENT\b|^(?:DEED|AGREEMENT) OF (?:AMENDMENT|VARIATION)\b"
)
SIGNALS = (
    # Judicial decisions
    _s("judgment", r"^(?:J\s*U\s*D\s*G\s*E?\s*M\s*E\s*N\s*T|O\s*R\s*D\s*E\s*R)$", 5, "title"),
    _s("judgment", r"^(?:COMMON\s+|ORAL\s+|FINAL\s+|CAV\s+)+(?:JUDGMENT|ORDER)\b", 5, "title"),
    _s("judgment", r"^(?:JUDGMENT|ORDER)\s*(?:&|AND)\s*ORDER$|^(?:INTERIM|DAILY)\s+ORDER$", 5, "title"),
    _s("judgment", r"^(?:OPINION OF THE COURT|PER CURIAM)$", 5, "title"),
    _s("judgment", r"^\s*(?:NON-?)?REPORTABLE\s*$", 3, "opening"),
    _s("judgment", r"^\s*CORAM\s*:?", 4, "opening"),
    _s(
        "judgment", r"\bHON'?BLE\s+(?:(?:THE\s+)?(?:CHIEF\s+)?(?:MR\.?|MS\.?|MRS\.?|DR\.?)?\s*)?JUSTICE\b", 2, "opening"
    ),
    _s("judgment", r"\b(?:pronounced|delivered)\s+on\b|\bdate of (?:decision|judgment|pronouncement)\b", 3, "body"),
    _s("judgment", r"\bdelivered the opinion of the Court\b", 5, "body"),
    _s("judgment", r"\b20\d\d\s+INSC\s+\d+\b|\bNeutral Citation\b", 3, "opening"),
    _s(
        "judgment",
        r"\b(?:petition|appeal|application|suit|revision)s?\b[^.\n]{0,40}\b(?:is|are|stands?|stand|be|are hereby|is hereby)\s+"
        r"(?:accordingly\s+)?(?:allowed|dismissed|disposed of|partly allowed|rejected|remanded)\b",
        2,
        "body",
    ),
    _s("judgment", r"^\s*\(?[A-Z][A-Z. ]{3,40}\)?\s*\n\s*(?:J\.|C\.?J\.?I?\.?|JUDGE)\s*$", 2, "body", flags=re.M),
    _s(
        "court",
        r"^\s*(?:IN\s+THE\s+|BEFORE\s+THE\s+)?(?:SUPREME COURT|HIGH COURT|UNITED STATES (?:DISTRICT )?COURT|COURT OF THE|DISTRICT COURT|"
        r"[A-Z ]*CONSUMER DISPUTES REDRESSAL|[A-Z ]*TRIBUNAL)\b",
        2,
        "top",
    ),
    # Court filings
    _s("pleading", r"\bWRIT PETITION\b(?!\s*\(?[A-Z/. ]*\)?\s*NO)", 4, "title", "writ_petition"),
    _s(
        "pleading",
        r"^(?:(?:CIVIL|CRIMINAL|AMENDED|FIRST|SECOND|VERIFIED|CONSUMER)\s+)*COMPLAINT(?:$|\s+(?:FOR|UNDER|TO|AGAINST|U/S)\b)",
        4,
        "title",
        "complaint",
    ),
    _s("pleading", r"^(?:PLAINT\b|SUIT FOR\b)", 4, "title", "plaint"),
    _s("pleading", r"^WRITTEN STATEMENT\b", 4, "title", "written_statement"),
    _s(
        "pleading",
        r"^(?:MEMO(?:RANDUM)? OF (?:CIVIL |CRIMINAL |FIRST |SECOND )?APPEAL|APPEAL (?:UNDER|AGAINST)\b|SPECIAL LEAVE PETITION(?!\s*\(?[A-Z/. ]*\)?\s*NO))",
        4,
        "title",
        "appeal",
    ),
    _s(
        "pleading",
        r"^(?:INTERLOCUTORY |MISC(?:ELLANEOUS|\.)? |CIVIL |CRIMINAL )?APPLICATION\s+(?:UNDER|FOR|SEEKING|ON BEHALF)\b",
        4,
        "title",
        "application",
    ),
    _s(
        "pleading",
        r"^(?:[A-Z]+\s+){0,3}(?:PETITION|APPLICATION)\s+(?:FILED\s+)?(?:FOR|TO|UNDER|U/S|SEEKING)\b|^PETITION$",
        4,
        "title",
    ),
    _s("pleading", r"^ANSWER(?:$|\s+(?:AND|TO)\b)", 4, "title", "written_statement"),
    _s("pleading", r"\bMOST RESPECTFULLY SHOWETH\b|\bTHE HUMBLE (?:PETITION|APPLICATION|APPEAL) OF\b", 4, "body"),
    _s(
        "pleading",
        r"\b(?:it is|petitioner|applicant|appellant|plaintiff|complainant)s?\b[^.\n]{0,40}\b(?:therefore\s+)?(?:most\s+)?(?:humbly|respectfully)\s+prayed?\b",
        3,
        "body",
    ),
    _s("pleading", r"^\s*(?:PRAYER|PRAYERS|PRAYER FOR RELIEF|RELIEF(?:S)? (?:SOUGHT|CLAIMED))\s*:?\s*$", 3, "body"),
    _s("pleading", r"^\s*WHEREFORE\b", 2, "body"),
    _s("pleading", r"\bDEMAND FOR JURY TRIAL\b|\bCAUSE OF ACTION\b", 2, "body"),
    _s("pleading", r"\bArticle\s+(?:226|227|32)\s+of the Constitution\b", 1, "opening", "writ_petition"),
    _s("pleading", r"\bAdvocate for the (?:Petitioner|Applicant|Appellant|Plaintiff|Complainant)s?\b", 1, "body"),
    _s(
        "motion",
        r"^(?:MOTION\b|(?:NOTICE OF )?MOTION (?:TO|FOR)\b|MEMORANDUM OF (?:LAW|POINTS AND AUTHORITIES)\b|BRIEF (?:FOR|IN|OF)\b|REPLY BRIEF\b)",
        5,
        "title",
    ),
    # Sworn statements
    _s(
        "affidavit",
        r"^(?:AFFIDAVIT|AFFIDAVIT IN (?:SUPPORT|REPLY|REJOINDER)\b|AFFIDAVIT OF\b|SWORN STATEMENT\b|STATUTORY DECLARATION\b)",
        5,
        "title",
    ),
    _s("affidavit", r"\bsolemnly\s+(?:affirm|swear|declare|state)\b|\bon (?:solemn )?oath\b", 2, "opening"),
    _s("affidavit", r"^\s*DEPONENT\s*$", 2, "body"),
    _s(
        "affidavit",
        r"\bthe deponent\b|\bI,\s+[A-Z][^,\n]{2,60},\s+(?:aged|son of|daughter of|wife of|s/o|d/o|w/o)\b",
        1,
        "opening",
    ),
    # Contracts
    _s(
        "agreement",
        r"^(?:THE\s+)?(?:[A-Z][\w&,\-]*\s+){0,6}(?:AGREEMENT|CONTRACT)$|^(?:LEASE|LICEN[CS]E) DEED\b|^LEAVE AND LICEN[CS]E(?:\s+AGREEMENT)?$|^MEMORANDUM OF UNDERSTANDING\b|^DEED OF (?:LEASE|SALE|GIFT|MORTGAGE|PARTNERSHIP)\b",
        4,
        "title",
    ),
    _s(
        "agreement",
        r"^(?:LETTER OF APPOINTMENT|APPOINTMENT LETTER|APPOINTMENT ORDER|OFFER (?:CUM APPOINTMENT )?LETTER|OFFER OF (?:EMPLOYMENT|APPOINTMENT)|EMPLOYMENT (?:LETTER|OFFER))\b",
        5,
        "title",
        "employment",
    ),
    _s(
        "agreement",
        r"^(?:Sub|Subject|Re)\s*[:.\-].*(?:\b(?:offer|appointment)\b.*\bletter\b|\boffer of (?:employment|appointment)\b|\bletter of appointment\b|\bappointment as\b)",
        5,
        "opening",
        "employment",
    ),
    _s(
        "agreement",
        r"\bTHIS\s+(?:[A-Z][A-Za-z\- ]{0,40}\s+)?(?:AGREEMENT|CONTRACT|DEED|LEASE)\b[^.\n]{0,40}\b(?:is|was)?\s*(?:made|entered|executed)\b",
        3,
        "top",
    ),
    _s("agreement", r"\bBY AND BETWEEN\b|\bentered into (?:by and )?between\b", 2, "top"),
    _s("agreement", r"\bIN WITNESS WHEREOF\b", 2, "body"),
    _s("agreement", r"\bNOW,?\s+THEREFORE\b[^.\n]{0,80}\b(?:parties|agree)", 1, "body"),
    _s("amendment", AMENDMENT_TITLE, 6, "title"),
    _s("amendment", r"\bThis (?:Amendment|Addendum)\b[^.\n]{0,80}\b(?:to|amends|supplements)\b", 3, "opening"),
    _s(
        "trust",
        r"\bTRUST (?:DEED|AGREEMENT)\b|^DEED OF TRUST\b|^DECLARATION OF TRUST\b|\bLAST WILL\b|\bWILL AND TESTAMENT\b|^WILL$|^(?:THE )?WILL OF\b",
        6,
        "title",
    ),
    _s("trust", r"\b(?:the )?(?:settlor|testator|testatrix)\b", 1, "opening"),
    # Legislation and government instruments
    _s("statute", r"^THE\s.{2,140}\b(?:ACT|CODE|ORDINANCE)(?:[ ,.]+(?:\d{4}|\d{2,4}\.))?\.?$", 5, "title", "act"),
    _s("statute", r"^(?:THE\s)?.{2,140}\bRULES(?:[ ,.]+\d{4})?\.?$", 4, "title", "rules"),
    _s("statute", r"^(?:THE\s)?.{2,140}\bREGULATIONS?(?:[ ,.]+\d{4})?\.?$", 4, "title", "regulation"),
    _s("statute", r"^\s*AN ACT\s*$", 4, "opening", "act"),
    _s("statute", r"\(\s*As modified up\s?to\b", 2, "opening"),
    _s("statute", r"\bBE it enacted\b|\bIt is hereby enacted\b", 5, "body", "act"),
    _s("statute", r"^\s*\d?\.?\s*\(1\)\s*These\s+(?:rules|regulations)\s+may be called\b", 5, "body"),
    _s("statute", r"\bShort title(?:,| and) (?:extent|commencement)\b", 3, "body"),
    _s("statute", r"\bThis Act may be called\b", 4, "body", "act"),
    _s(
        "statute",
        r"\b(?:[A-Z][a-z]+ |President'?s |GUJARAT |BOMBAY |CENTRAL )?(?:ACT|ORDINANCE) NO\.\s*[A-Z0-9]+\s+OF\s+\d{4}\b",
        3,
        "opening",
        "act",
    ),
    _s("statute", r"\bthe following rules\b|\bThese rules may be called\b", 3, "body", "rules"),
    _s("statute", r"\bThese regulations may be called\b", 3, "body", "regulation"),
    _s("notification", r"^(?:NOTIFICATION|CORRIGENDUM)S?$|^NOTIFICATION\s+NO\b", 5, "title", "notification"),
    _s("notification", r"^(?:CIRCULAR|OFFICE MEMORANDUM|OFFICE ORDER)(?:$|\s+NO\b)", 5, "title", "circular"),
    _s("notification", r"^GOVERNMENT RESOLUTION\b|^RESOLUTION(?:$|\s+NO\b)", 5, "title", "resolution"),
    _s("notification", r"\bIn exercise of the powers conferred (?:by|under)\b", 2, "body"),
    _s("notification", r"\bBy order and in the name of the Governor\b", 4, "body"),
    _s("notification", r"\bGazette\b", 1, "opening"),
    _s("notification", r"^\s*PUBLISHED BY AUTHORITY\s*$", 3, "opening"),
    _s(
        "notification",
        r"\bSachivalaya\b|\bMantralaya\b|\bGovernment of [A-Z][a-z]+\b[^\n]{0,40}\bDepartment\b",
        2,
        "opening",
    ),
    _s(
        "notification",
        r"\bhereby (?:notif(?:y|ies)|appoints?|directs?|specif(?:y|ies)|rescinds?|supersedes?)\b",
        1,
        "body",
    ),
    # Correspondence
    _s(
        "legal_notice",
        r"^(?:LEGAL\s+NOTICE|DEMAND\s+NOTICE|STATUTORY\s+NOTICE|NOTICE\s+UNDER\s+SECTION|NOTICE\s+U/S|REPLY\s+TO\s+(?:THE\s+)?(?:LEGAL\s+)?NOTICE|(?:LEGAL\s+)?NOTICE\s+OF\s+DEMAND)\b",
        6,
        "title",
    ),
    _s(
        "legal_notice",
        r"\b(?:under|upon|on)\s+(?:the\s+)?(?:instructions?|authority)\s+(?:from|of)\b[^.\n]{0,40}\b(?:my|our) clients?\b|\b(?:my|our) clients?\b[^.\n]{0,80}\b(?:instructed|states?|denies|submits)\b|\b(?:instructed|briefed) by (?:my|our) clients?\b",
        4,
        "body",
    ),
    _s(
        "legal_notice",
        r"^(?:Sub|Subject|Re)\s*[:.\-].*\b(?:legal notice|your (?:legal )?notice|notice dated|demand notice|reply to)\b",
        4,
        "opening",
    ),
    _s("legal_notice", r"\byou are hereby (?:called upon|requested|directed)\b", 3, "body"),
    _s("legal_notice", r"\b(?:REGD\.?|REGISTERED)\s+(?:POST|A\.?D\.?)|\bSPEED POST\b", 1, "opening"),
    _s("correspondence", r"^(?:Subject|Sub|Re)\s*[:.-]", 2, "opening"),
    _s("correspondence", r"^(?:From|To|Sent|Date)\s*:", 1, "opening"),
    _s("correspondence", r"^Dear\s+(?:Sir|Madam|Mr|Ms|Mrs|Dr|[A-Z][a-z]+)", 2, "opening"),
    _s("correspondence", r"^\s*(?:Yours\s+(?:faithfully|sincerely|truly)|Sincerely|Regards|Best regards)\b", 2, "body"),
    _s("correspondence", r"^Message-ID\s*:", 3, "opening"),
    # Documents outside the taxonomy: a strong title here sends the document to the model.
    _s(
        "unknown",
        r"^MINUTES OF\b|^(?:TAX\s+)?INVOICE\b|^RECEIPT\b|^(?:BANK\s+)?STATEMENT OF ACCOUNTS?\b|^AGENDA\b",
        6,
        "title",
    ),
    # Transcripts
    _s(
        "transcript",
        r"\bDEPOSITION\b|\bTRANSCRIPT OF (?:PROCEEDINGS|HEARING|TESTIMONY)\b|\bEVIDENCE OF\s+(?:P\.?W|D\.?W)\.?\s*\d",
        5,
        "title",
    ),
    _s("transcript", r"\bEXAMINATION[- ]IN[- ]CHIEF\b|\bCROSS[- ]EXAMINATION\b", 2, "body"),
)
SUBTYPE_HINTS = {
    "agreement": (
        (
            "lease",
            r"\bLEASE\b|\bLEAVE AND LICEN[CS]E\b|\b(?:LESSOR|LESSEE|LICENSOR|LICENSEE|LANDLORD|TENANT)\b|\bTENANCY\b",
        ),
        ("nda", r"\bNON[- ]DISCLOSURE\b|\bCONFIDENTIALITY AGREEMENT\b|\bNDA\b"),
        ("employment", r"\bEMPLOYMENT\b|\bAPPOINTMENT\b|\bEMPLOYEE\b"),
        ("loan", r"\bLOAN\b|\bBORROWER\b|\bLENDER\b|\bFACILITY AGREEMENT\b"),
        ("service", r"\bSERVICES?\s+AGREEMENT\b|\bCONSULT(?:ING|ANCY)\b|\bSERVICE PROVIDER\b|\bMASTER SERVICES\b"),
    ),
    "trust": (("will", r"\bWILL\b|\bTESTAMENT\b|\bTESTAT(?:OR|RIX)\b"), ("trust_deed", r"\bTRUST\b")),
    "statute": (
        ("rules", r"\bRULES\b"),
        ("regulation", r"\bREGULATIONS?\b"),
        ("act", r"\bACT\b|\bCODE\b|\bORDINANCE\b"),
    ),
    "correspondence": (("email", r"^(?:Message-ID|In-Reply-To|Sent)\s*:|^From:.*@"), ("letter", r"^Dear\b|^Yours\b")),
}


def _lines(pages):
    for page in pages:
        offset = 0
        for line in page.text.splitlines(keepends=True):
            stripped = line.rstrip()
            lead = len(stripped) - len(stripped.lstrip())
            if stripped.strip():
                yield page, offset + lead, offset + len(stripped), stripped.strip()
            offset += len(line)


def _span(page, start, end):
    return asdict(page.span(start, end))


def _title_like(text):
    words = text.split()
    letters = [c for c in text if c.isalpha()]
    mostly_upper = bool(letters) and sum(c.isupper() for c in letters) / len(letters) >= 0.7
    capitalized = sum(word[:1].isupper() for word in words) / len(words) >= 0.6 if words else False
    if mostly_upper and len(words) <= 2 * TITLE_MAX_WORDS and len(text) <= 240:
        return True  # Long all-caps headings, e.g. "PETITION FILED UNDER SECTION 5 OF THE LIMITATION ACT ..."
    return 0 < len(words) <= TITLE_MAX_WORDS and len(text) <= 140 and (mostly_upper or len(words) <= 8 or capitalized)


def _body_pages(pages):
    # Primary-document wording is concentrated at the start and the end; attachments sit in between.
    return pages if len(pages) <= 5 else [*pages[:3], *pages[-2:]]


def classify_rules(pages, blocks=()):
    """Classify with rules only. Returns the classification record stored on the profile."""
    opening = list(_lines(pages[:2]))[:OPENING_LINES]
    title_candidates = [
        (block["text"].strip(), block["sources"])
        for block in blocks
        if block.get("kind") in {"title", "section_header"}
        and block.get("sources")
        and block["sources"][0]["page_number"] in {1, 2}
    ][:18]
    for index, (page, start, end, text) in enumerate(opening):
        title_candidates.append((text, [_span(page, start, end)]))
        # Titles often wrap over two or three short lines.
        joined, last = text, end
        for page2, _start2, end2, text2 in opening[index + 1 : index + 3]:
            if (
                page2 is not page
                or len(text2) > 70
                or len(joined) > 120
                or not (text2.isupper() or text2[:1].isupper())
            ):
                break
            joined, last = f"{joined} {text2}", end2
            title_candidates.append((joined, [_span(page, start, last)]))
    title_candidates = [(text, sources) for text, sources in title_candidates if _title_like(text)]

    scores = {kind: 0 for kind in TYPES}
    evidence = {kind: [] for kind in TYPES}
    subtype_votes = {kind: {} for kind in TYPES}
    first_title = {}
    for signal in SIGNALS:
        hit = None
        if signal.zone == "title":
            for position, (text, sources) in enumerate(title_candidates):
                if signal.pattern.search(text):
                    hit = sources
                    # Earlier headings describe the primary document; later ones are often attachments.
                    first_title.setdefault(signal.type, (position, text, sources))
                    if position < first_title[signal.type][0]:
                        first_title[signal.type] = (position, text, sources)
                    break
        else:
            scope = (
                opening[:TOP_LINES]
                if signal.zone == "top"
                else opening
                if signal.zone == "opening"
                else list(_lines(_body_pages(pages)))
            )
            for page, start, _end, text in scope:
                match = signal.pattern.search(text)
                if match:
                    hit = [_span(page, start + match.start(), start + match.end())]
                    break
            if hit is None and signal.pattern.flags & re.M:
                for page in _body_pages(pages):
                    match = signal.pattern.search(page.text)
                    if match and match.end() > match.start():
                        hit = [_span(page, match.start(), match.end())]
                        break
        if hit is None:
            continue
        if signal.type == "court":
            for kind, weight in COURT_WEIGHTS.items():
                scores[kind] += weight
                evidence[kind].extend(hit[:1])
            continue
        scores[signal.type] += signal.weight
        evidence[signal.type].extend(hit[:1])
        if signal.subtype:
            subtype_votes[signal.type][signal.subtype] = (
                subtype_votes[signal.type].get(signal.subtype, 0) + signal.weight
            )

    # The heading nearest the top decides between types that both have title signals.
    if first_title:
        top_position = min(position for position, _, _ in first_title.values())
        for kind, (position, _, _) in first_title.items():
            if position == top_position:
                scores[kind] += 2
    outside = scores.pop("unknown")
    for general, specific in SPECIALIZATIONS.items():
        general_title = first_title.get(general, (10**6,))[0]
        for kind in specific:
            if kind in first_title and first_title[kind][0] <= general_title:
                scores[kind] = max(scores[kind], scores[general] + CONFIDENT_MARGIN)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], TYPES.index(item[0])))
    (best, top), (_, second) = ranked[0], ranked[1]
    confident = top >= CONFIDENT_SCORE and top - second >= CONFIDENT_MARGIN
    if first_title:
        # The first heading names the primary document; attachments (a verifying affidavit, an annexed
        # agreement) can outscore it on wording alone. Prefer the heading when it is close, and let the
        # model confirm.
        top_position = min(item[0] for item in first_title.values())
        heading_types = [kind for kind, item in first_title.items() if item[0] == top_position and kind != "unknown"]
        if heading_types and best not in heading_types:
            heading_type = max(heading_types, key=lambda kind: scores[kind])
            if scores[heading_type] >= top - 3:
                best, top, confident = heading_type, scores[heading_type], False
    kind = best if top >= MINIMUM_SCORE else "unknown"
    if outside and first_title.get("unknown", (10**6,))[0] <= min(
        (p for p, _, _ in first_title.values()), default=10**6
    ):
        kind, confident = "unknown", False
    subtype = _subtype(kind, subtype_votes[kind], first_title.get(kind), pages) if kind != "unknown" else None
    title = first_title.get(kind) or (min(first_title.values(), key=lambda item: item[0]) if first_title else None)
    return {
        "type": kind,
        "subtype": subtype,
        "method": "rule",
        "confident": confident and kind != "unknown",
        "score": top,
        "evidence": evidence[kind][:4] if kind != "unknown" else [],
        "alternatives": [{"type": name, "score": score} for name, score in ranked[:3] if score > 0 and name != kind],
        "title": {"text": title[1], "sources": title[2]} if title else None,
    }


def _subtype(kind, votes, title, pages):
    if kind == "judgment" and not votes:
        return (
            "order"
            if title and re.search(r"\bORDER\b", title[1], re.I) and not re.search(r"JUDGMENT", title[1], re.I)
            else "judgment"
        )
    if votes:
        return max(votes.items(), key=lambda item: item[1])[0]
    hints = SUBTYPE_HINTS.get(kind)
    if not hints:
        return None
    text = (title[1] + "\n") if title else ""
    text += "\n".join(page.text for page in pages[:2])[:6000]
    for subtype, pattern in hints:
        flags = re.M if subtype in {"email", "letter"} else 0
        if title and re.search(pattern, title[1], flags):
            return subtype
    for subtype, pattern in hints:
        flags = re.M if subtype in {"email", "letter"} else 0
        if re.search(pattern, text, flags):
            return subtype
    return None


def classify(pages, blocks):
    """Rule classification as a profile: type, subtype, evidence and the title it was based on, falling
    back to a Subject/Re line for the title."""
    classification = classify_rules(pages, blocks)
    title = classification.pop("title")
    if title:
        title_field = make_field(title["text"], title["sources"])
    else:
        title_field = make_field()
        subject = re.compile(r"^(?:Subject|Sub|Re)\s*[:.-][ \t]*(?P<value>\S.+)$", re.I)
        for page, start, end, line in list(text_lines(pages[:2]))[:75]:
            if match := subject.match(line):
                title_field = make_field(match["value"].strip(), [source_span(page, start, end)])
                break
    return {
        "type": classification["type"],
        "subtype": classification["subtype"],
        "classification": classification,
        "classification_basis": classification["evidence"],
        "metadata": {"title": title_field},
    }
