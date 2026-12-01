"""Versioned extraction contracts: the document types LexIntel recognizes and the fields each one carries.

The registry is the single source of truth. The classifier may only emit types listed in
TYPES, the model prompt and output schema are generated from these definitions, and the
API serves them to the frontend.
"""

from dataclasses import asdict, dataclass
from enum import StrEnum
from types import MappingProxyType

SCHEMA_VERSION = 2


class ValueType(StrEnum):
    TEXT = "text"
    DATE = "date"
    PARTY = "party"  # {"name", "role"}
    PERSON = "person"  # a name
    IDENTIFIER = "identifier"
    REFERENCE = "reference"  # a cited document, act, order or provision
    MONEY = "money"  # {"amount", "currency"}
    DURATION = "duration"  # {"value", "unit"}
    LABEL = "label"  # one of Field.choices


class Status(StrEnum):
    FOUND = "found"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    CONFLICTING = "conflicting"
    CONDITIONAL = "conditional"
    UNREADABLE = "unreadable"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    description: str
    value_type: ValueType = ValueType.TEXT
    multiple: bool = False
    exclusions: tuple[str, ...] = ()
    choices: tuple[str, ...] = ()
    group: str = "identity"

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Schema:
    key: str
    label: str
    family: str
    fields: tuple[Field, ...]
    parent: str | None = None
    subtypes: tuple[str, ...] = ()
    primary_date: str | None = None


T = ValueType


def f(key, label, description, value_type=T.TEXT, *, multiple=False, exclusions=(), choices=(), group="identity"):
    return Field(key, label, description, value_type, multiple, tuple(exclusions), tuple(choices), group)


# Reused definitions keep keys and wording identical wherever a field appears.
COURT = f(
    "court",
    "Court",
    "Court in which the current proceeding is pending or was decided",
    exclusions=("courts named only in cited cases or lower-court history",),
    group="court",
)
CASE_NUMBER = f(
    "case_number",
    "Case number",
    "Number of the current proceeding as written in the caption or title",
    T.IDENTIFIER,
    multiple=True,
    exclusions=("case numbers of cited judgments", "numbers of impugned or lower-court orders"),
    group="court",
)
STATUTES_CITED = f(
    "statutes_cited",
    "Statutes cited",
    "Acts, rules and provisions invoked, e.g. 'Section 138 of the Negotiable Instruments Act, 1881'",
    T.REFERENCE,
    multiple=True,
    group="references",
)
SENDER = f("sender", "Sender", "Person or firm that sent this communication", T.PERSON, group="parties")
RECIPIENT = f("recipient", "Recipient", "Person or entity it is addressed to", T.PERSON, group="parties")
SUBJECT = f("subject", "Subject", "Subject line or stated subject")

COMMON = Schema(
    "common",
    "Common",
    "other",
    (
        f("title", "Title", "Title of this document as printed, not of an attached or quoted document"),
        f(
            "document_date",
            "Document date",
            "Primary date of this document; filled from the type's main date field",
            T.DATE,
            group="dates",
        ),
        f(
            "parties",
            "Parties",
            "Named parties to this document or proceeding, each with their role",
            T.PARTY,
            multiple=True,
            group="parties",
        ),
        f(
            "jurisdiction",
            "Jurisdiction",
            "Country code of the court or authority, optionally with state, e.g. IN, IN-GJ, US",
            exclusions=("jurisdictions merely mentioned",),
        ),
        f(
            "issuing_authority",
            "Issuing authority",
            "Court, government body or official that issued the document",
            T.PERSON,
            exclusions=("contracting parties", "litigants", "the sender of a letter or notice"),
        ),
        f(
            "document_identifiers",
            "Identifiers",
            "Reference numbers assigned to this document itself",
            T.IDENTIFIER,
            multiple=True,
        ),
        f("language", "Language", "Language of the document text as an ISO 639-1 code"),
    ),
)

JUDGMENT = Schema(
    "judgment",
    "Judgment / order",
    "judicial_decision",
    (
        COURT,
        CASE_NUMBER,
        f("case_title", "Case title", "Cause title of the current case, e.g. 'A v. B'", group="court"),
        f(
            "neutral_citation",
            "Neutral citation",
            "Neutral citation assigned to this decision",
            T.IDENTIFIER,
            multiple=True,
            exclusions=("citations of other decisions",),
            group="court",
        ),
        f(
            "judges",
            "Judges",
            "Judges on the bench deciding this case",
            T.PERSON,
            multiple=True,
            exclusions=("judges of lower courts or cited cases",),
            group="court",
        ),
        f(
            "decision_date",
            "Decision date",
            "Date this decision was pronounced or delivered",
            T.DATE,
            exclusions=("dates of cited judgments", "hearing or reserved dates", "dates of impugned orders"),
            group="dates",
        ),
        f(
            "counsel",
            "Counsel",
            "Advocates appearing, with the side they represent",
            T.PERSON,
            multiple=True,
            group="parties",
        ),
        f(
            "disposition",
            "Disposition",
            "Final outcome of the current proceeding",
            T.LABEL,
            choices=("allowed", "dismissed", "partly_allowed", "disposed", "remanded", "other"),
            group="outcome",
        ),
        f(
            "lower_court_decisions",
            "Decisions under challenge",
            "Orders or judgments of lower courts under review",
            T.REFERENCE,
            multiple=True,
            group="references",
        ),
        STATUTES_CITED,
    ),
    "common",
    ("judgment", "order"),
    "decision_date",
)

PLEADING = Schema(
    "pleading",
    "Court filing",
    "court_filing",
    (
        COURT,
        CASE_NUMBER,
        f("filing_date", "Filing date", "Date this filing was filed, or the date at its end", T.DATE, group="dates"),
        f(
            "relief_sought",
            "Relief sought",
            "Each prayer or relief requested, quoted briefly",
            multiple=True,
            exclusions=("relief granted by a court",),
            group="outcome",
        ),
        f(
            "impugned_orders",
            "Impugned orders",
            "Orders or decisions challenged by this filing",
            T.REFERENCE,
            multiple=True,
            group="references",
        ),
        STATUTES_CITED,
        f(
            "annexures",
            "Annexures",
            "Annexures or exhibits referenced, e.g. 'Annexure P-1'",
            T.REFERENCE,
            multiple=True,
            group="references",
        ),
        f(
            "patent_numbers",
            "Patent numbers",
            "Patent numbers asserted",
            T.IDENTIFIER,
            multiple=True,
            group="references",
        ),
    ),
    "common",
    ("writ_petition", "plaint", "complaint", "written_statement", "appeal", "application"),
    "filing_date",
)

MOTION = Schema("motion", "Motion / brief", "court_filing", (), "pleading", (), "filing_date")

AFFIDAVIT = Schema(
    "affidavit",
    "Affidavit",
    "sworn_statement",
    (
        f("deponent", "Deponent", "Person making the sworn statement", T.PERSON, group="parties"),
        f(
            "deponent_role",
            "Deponent role",
            "Capacity in which the deponent swears, e.g. petitioner, director",
            group="parties",
        ),
        CASE_NUMBER,
        COURT,
        f("execution_date", "Execution date", "Date the affidavit was sworn or affirmed", T.DATE, group="dates"),
        f("execution_place", "Place", "Place where it was sworn", group="dates"),
        f(
            "attesting_authority",
            "Attested by",
            "Notary or oath commissioner who attested it",
            T.PERSON,
            group="parties",
        ),
        f("exhibits", "Exhibits", "Exhibits or annexures referred to", T.REFERENCE, multiple=True, group="references"),
    ),
    "common",
    (),
    "execution_date",
)

AGREEMENT = Schema(
    "agreement",
    "Agreement",
    "contract",
    (
        f(
            "agreement_date",
            "Agreement date",
            "Date this agreement was made or executed",
            T.DATE,
            exclusions=("dates of earlier agreements referred to",),
            group="dates",
        ),
        f("effective_date", "Effective date", "Date the agreement takes effect, if stated", T.DATE, group="dates"),
        f("expiration_date", "Expiry date", "Explicit expiry date; not a calculated one", T.DATE, group="dates"),
        f(
            "signature_dates",
            "Signature dates",
            "Dates written beside signatures",
            T.DATE,
            multiple=True,
            group="dates",
        ),
        f("term", "Term", "Stated duration of the agreement", T.DURATION, group="terms"),
        f(
            "signatories",
            "Signatories",
            "People who sign on behalf of a party, with their capacity",
            T.PERSON,
            multiple=True,
            exclusions=("witnesses", "notaries", "people only named in the recitals"),
            group="parties",
        ),
        f("governing_law", "Governing law", "Law expressly chosen to govern the agreement", group="terms"),
        f("forum", "Forum", "Courts or arbitration seat agreed for disputes", group="terms"),
        f(
            "consideration",
            "Consideration",
            "Price, fee or other monetary consideration",
            T.MONEY,
            multiple=True,
            group="terms",
        ),
        f("defined_terms", "Defined terms", "Terms given an express definition", multiple=True, group="terms"),
    ),
    "common",
    ("lease", "nda", "service", "employment", "loan"),
    "agreement_date",
)

LEASE = Schema(
    "lease",
    "Lease / licence",
    "contract",
    (
        f("property_address", "Property", "Address of the premises let or licensed", group="terms"),
        f("rent", "Rent / licence fee", "Periodic rent or licence fee", T.MONEY, group="terms"),
        f("security_deposit", "Security deposit", "Refundable security deposit", T.MONEY, group="terms"),
        f(
            "lock_in_period",
            "Lock-in period",
            "Period during which neither party may terminate",
            T.DURATION,
            group="terms",
        ),
    ),
    "agreement",
)
NDA = Schema(
    "nda",
    "Non-disclosure agreement",
    "contract",
    (
        f(
            "confidentiality_period",
            "Confidentiality period",
            "How long the confidentiality obligations last",
            T.DURATION,
            group="terms",
        ),
        f("disclosure_purpose", "Purpose", "Purpose for which information is disclosed", group="terms"),
    ),
    "agreement",
)
EMPLOYMENT = Schema(
    "employment",
    "Employment agreement",
    "contract",
    (
        f("designation", "Designation", "Job title or designation of the employee", group="terms"),
        f("compensation", "Compensation", "Salary or CTC", T.MONEY, group="terms"),
        f("notice_period", "Notice period", "Notice required to end employment", T.DURATION, group="terms"),
    ),
    "agreement",
)
LOAN = Schema(
    "loan",
    "Loan agreement",
    "contract",
    (
        f("principal", "Principal", "Loan amount", T.MONEY, group="terms"),
        f("interest_rate", "Interest rate", "Stated rate of interest", group="terms"),
        f("security", "Security", "Collateral or security for the loan", group="terms"),
    ),
    "agreement",
)

AMENDMENT = Schema(
    "amendment",
    "Amendment / addendum",
    "amendment",
    (f("amended_agreement", "Amends", "Agreement this document amends", T.REFERENCE, group="references"),),
    "agreement",
    (),
    "agreement_date",
)
TRUST = Schema(
    "trust", "Trust deed / will", "estate_and_trust", (), "agreement", ("trust_deed", "will"), "agreement_date"
)

STATUTE = Schema(
    "statute",
    "Act / rules",
    "legislation",
    (
        f("short_title", "Short title", "Official short title of the instrument"),
        f("act_number", "Act number", "Number of the act or rules, e.g. 'Act No. 12 of 1961'", T.IDENTIFIER),
        f("act_year", "Year", "Year of the instrument"),
        f(
            "enactment_date",
            "Enacted",
            "Date of enactment, assent or first publication as stated",
            T.DATE,
            group="dates",
        ),
        f("commencement_date", "In force from", "Date it comes into force, if stated", T.DATE, group="dates"),
        f("territorial_extent", "Extent", "Territory the instrument extends to"),
        f("amends", "Amends", "Instruments this one amends", T.REFERENCE, multiple=True, group="references"),
        f("repeals", "Repeals", "Instruments this one repeals", T.REFERENCE, multiple=True, group="references"),
    ),
    "common",
    ("act", "rules", "regulation"),
    "enactment_date",
)

NOTIFICATION = Schema(
    "notification",
    "Notification / circular",
    "government_instrument",
    (
        f(
            "notification_number",
            "Notification no.",
            "Number of this notification or circular",
            T.IDENTIFIER,
            exclusions=("numbers of notifications it supersedes or refers to",),
        ),
        f("department", "Department", "Issuing department or ministry", group="parties"),
        f(
            "notification_date",
            "Dated",
            "Date of this notification",
            T.DATE,
            exclusions=("dates of superseded or referenced notifications",),
            group="dates",
        ),
        f("effective_date", "Effective from", "Date it takes effect, if stated", T.DATE, group="dates"),
        f("parent_act", "Parent act", "Act under which it is issued", T.REFERENCE, group="references"),
        f(
            "enabling_provisions",
            "Powers used",
            "Provisions conferring the power exercised",
            T.REFERENCE,
            multiple=True,
            group="references",
        ),
        f("gazette_reference", "Gazette", "Gazette in which it is published", T.REFERENCE, group="references"),
        SUBJECT,
        f(
            "supersedes",
            "Supersedes",
            "Notifications or orders it supersedes or rescinds",
            T.REFERENCE,
            multiple=True,
            group="references",
        ),
    ),
    "common",
    ("notification", "circular", "resolution"),
    "notification_date",
)

LEGAL_NOTICE = Schema(
    "legal_notice",
    "Legal notice",
    "correspondence",
    (
        SENDER,
        RECIPIENT,
        f("on_behalf_of", "On behalf of", "Client on whose instructions the notice is sent", T.PERSON, group="parties"),
        f("notice_date", "Notice date", "Date of this notice", T.DATE, group="dates"),
        SUBJECT,
        f("amount_demanded", "Amount demanded", "Sum demanded from the recipient", T.MONEY, group="terms"),
        f("response_deadline", "Deadline", "Time given to comply or reply, e.g. '15 days of receipt'", group="terms"),
        STATUTES_CITED,
    ),
    "common",
    (),
    "notice_date",
)

CORRESPONDENCE = Schema(
    "correspondence",
    "Letter / email",
    "correspondence",
    (
        SENDER,
        RECIPIENT,
        f("sent_date", "Sent", "Date of this message, not of a quoted earlier message", T.DATE, group="dates"),
        SUBJECT,
        f("message_id", "Message-ID", "Message identifier header", T.IDENTIFIER),
        f("in_reply_to", "In reply to", "Identifier of the message replied to", T.IDENTIFIER),
    ),
    "common",
    ("letter", "email"),
    "sent_date",
)

TRANSCRIPT = Schema(
    "transcript",
    "Transcript",
    "supporting_evidence",
    (
        COURT,
        CASE_NUMBER,
        f("session_date", "Session date", "Date of the recorded session", T.DATE, group="dates"),
        f("witness", "Witness", "Witnesses examined", T.PERSON, multiple=True, group="parties"),
    ),
    "common",
    (),
    "session_date",
)

UNKNOWN = Schema("unknown", "Unclassified", "other", (), "common")

_SCHEMAS = (
    COMMON,
    JUDGMENT,
    PLEADING,
    MOTION,
    AFFIDAVIT,
    AGREEMENT,
    LEASE,
    NDA,
    EMPLOYMENT,
    LOAN,
    AMENDMENT,
    TRUST,
    STATUTE,
    NOTIFICATION,
    LEGAL_NOTICE,
    CORRESPONDENCE,
    TRANSCRIPT,
    UNKNOWN,
)
REGISTRY = MappingProxyType({schema.key: schema for schema in _SCHEMAS})
if len(REGISTRY) != len(_SCHEMAS):
    raise ValueError("Duplicate schema keys")

# Types the classifier can emit, in display order.
TYPES = (
    "judgment",
    "pleading",
    "motion",
    "affidavit",
    "agreement",
    "amendment",
    "trust",
    "statute",
    "notification",
    "legal_notice",
    "correspondence",
    "transcript",
    "unknown",
)
SUBTYPE_SCHEMAS = {"lease", "nda", "employment", "loan"}


def resolve_fields(key: str, subtype: str | None = None) -> tuple[Field, ...]:
    """Fields for a type (and optional subtype) in stable order, inherited from the parent chain."""
    if key not in TYPES:
        key = "unknown"
    start = subtype if subtype in SUBTYPE_SCHEMAS and REGISTRY[subtype].parent == key else key
    chain, cursor = [], start
    while cursor is not None:
        if cursor in chain:
            raise ValueError(f"Schema inheritance cycle: {cursor}")
        chain.append(cursor)
        cursor = REGISTRY[cursor].parent
    fields = {}
    for name in reversed(chain):
        for field in REGISTRY[name].fields:
            if field.key in fields and fields[field.key] != field:
                raise ValueError(f"Conflicting definition of inherited field: {field.key}")
            fields[field.key] = field
    return tuple(fields.values())


def primary_date(key: str) -> str | None:
    while key is not None:
        schema = REGISTRY[key if key in REGISTRY else "unknown"]
        if schema.primary_date:
            return schema.primary_date
        key = schema.parent
    return None


def describe(key: str) -> dict:
    """JSON description of a type for API clients."""
    schema = REGISTRY[key]
    return {
        "key": key,
        "label": schema.label,
        "family": schema.family,
        "version": SCHEMA_VERSION,
        "subtypes": list(schema.subtypes),
        "primary_date": primary_date(key),
        "fields": [field.as_dict() for field in resolve_fields(key)],
        "subtype_fields": {
            subtype: [field.as_dict() for field in REGISTRY[subtype].fields]
            for subtype in schema.subtypes
            if subtype in SUBTYPE_SCHEMAS
        },
    }


# Validate contracts at import rather than discovering invalid definitions during a job.
for _key in TYPES:
    resolve_fields(_key)
    for _subtype in REGISTRY[_key].subtypes:
        resolve_fields(_key, _subtype)
if any(REGISTRY[s].parent not in TYPES for s in SUBTYPE_SCHEMAS):
    raise ValueError("Subtype schemas must extend a classifier type")
