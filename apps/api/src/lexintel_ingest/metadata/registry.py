"""Versioned extraction contracts, independent of any extraction provider."""
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class ValueType(StrEnum):
    TEXT = "text"
    DATE = "date"
    ENTITY = "entity"
    IDENTIFIER = "identifier"
    REFERENCE = "reference"
    MONEY = "money"
    EVENT = "event"
    DURATION = "duration"
    STATEMENT = "statement"


@dataclass(frozen=True)
class Field:
    key: str
    description: str
    value_type: ValueType = ValueType.TEXT
    multiple: bool = False
    preferred_sections: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    evidence_required: bool = True
    semantic: bool = False


@dataclass(frozen=True)
class Schema:
    key: str
    family: str
    fields: tuple[Field, ...]
    parent: str | None = None
    version: int = 1


def f(key, description, value_type=ValueType.TEXT, *, multiple=False, sections=(), exclusions=(), semantic=False):
    return Field(key, description, value_type, multiple, sections, exclusions, True, semantic)


T = ValueType
COMMON = Schema("common", "other", (
    f("title", "Title of the primary document, not an incorporated document", sections=("header",)),
    f("language", "Language of the document text"),
    f("jurisdiction", "Jurisdiction of the primary document; not merely a referenced jurisdiction"),
    f("document_identifiers", "Identifiers assigned to this document", T.IDENTIFIER, multiple=True),
    f("parties", "Named parties and their roles in this document", T.ENTITY, multiple=True),
    f("issuing_authority", "Authority responsible for issuing this document", T.ENTITY),
    f("document_dates", "Dates with explicitly identified event roles", T.EVENT, multiple=True),
    f("referenced_documents", "Other documents explicitly referenced", T.REFERENCE, multiple=True),
    f("document_version", "Version or revision label explicitly stated"),
))
COURT = Schema("court_document", "court_filing", (
    f("case_number", "Identifiers of the current proceedings", T.IDENTIFIER, multiple=True, sections=("caption",), exclusions=("cited cases",)),
    f("court", "Court hearing or deciding the current proceedings", sections=("caption",)),
    f("neutral_citation", "Neutral citation assigned to this document", T.IDENTIFIER, multiple=True, exclusions=("cited decisions",)),
    f("counsel", "Advocates and represented parties", T.ENTITY, multiple=True),
    f("statutory_references", "Statutes and provisions explicitly invoked", T.REFERENCE, multiple=True),
), "common")
JUDGMENT = Schema("judgment", "judicial_decision", (
    f("case_title", "Caption of the current case", sections=("caption",)),
    f("court_level", "Level of the deciding court"),
    f("bench", "Named bench of the court"),
    f("judges", "Judges deciding the current case", T.ENTITY, multiple=True, sections=("coram", "signature")),
    f("judgment_author", "Author of the current judicial opinion", T.ENTITY),
    f("decision_date", "Date the current court delivered this decision", T.DATE, sections=("preamble", "signature"), exclusions=("cited judgments", "hearing dates", "challenged orders")),
    f("reserved_date", "Date the decision was reserved", T.DATE),
    f("hearing_dates", "Dates of hearings in the current proceedings", T.DATE, multiple=True),
    f("connected_cases", "Proceedings heard together", T.REFERENCE, multiple=True),
    f("lower_court_decisions", "Decisions under review", T.REFERENCE, multiple=True),
    f("cited_precedents", "Other judicial decisions cited", T.REFERENCE, multiple=True),
    f("disposition", "Actual outcome of the current proceeding", T.STATEMENT, sections=("conclusion",), semantic=True),
    f("directions", "Operative directions issued by the court", T.STATEMENT, multiple=True, semantic=True),
    f("issues", "Issues addressed by the court", T.STATEMENT, multiple=True, semantic=True),
    f("findings", "Findings made by the court, not party submissions", T.STATEMENT, multiple=True, semantic=True),
    f("arguments", "Attributed party submissions", T.STATEMENT, multiple=True, semantic=True),
    f("reasoning", "Reasons expressed by the deciding court", T.STATEMENT, multiple=True, semantic=True),
), "court_document")
AGREEMENT = Schema("agreement", "contract", (
    f("agreement_date", "Date of the current agreement", T.DATE, sections=("recitals",)),
    f("effective_date", "Date this agreement becomes effective, if explicit", T.DATE),
    f("expiration_date", "Explicit expiration date, not a calculated date", T.DATE),
    f("signature_dates", "Dates stated alongside signatures", T.DATE, multiple=True),
    f("signatories", "People signing and their capacities", T.ENTITY, multiple=True),
    f("governing_law", "Law expressly governing the agreement", sections=("governing_law",)),
    f("forum", "Agreed dispute forum", sections=("dispute_resolution",)),
    f("consideration", "Express monetary consideration", T.MONEY, multiple=True),
    f("term", "Stated duration of the agreement", T.DURATION),
    f("renewal", "Renewal conditions", T.STATEMENT, semantic=True),
    f("termination", "Termination grounds and notice requirements", T.STATEMENT, multiple=True, semantic=True),
    f("payment_schedule", "Payment amounts, timing and conditions", T.STATEMENT, multiple=True, semantic=True),
    f("obligations", "Obligated party, action and stated conditions", T.STATEMENT, multiple=True, semantic=True),
    f("dispute_resolution", "Agreed dispute process", T.STATEMENT, semantic=True),
    f("confidentiality", "Express confidentiality terms", T.STATEMENT, multiple=True, semantic=True),
    f("indemnity", "Express indemnities", T.STATEMENT, multiple=True, semantic=True),
    f("liability", "Express liability terms", T.STATEMENT, multiple=True, semantic=True),
    f("defined_terms", "Terms explicitly defined", multiple=True),
), "common")
FILING = Schema("pleading", "court_filing", (
    f("filing_date", "Filing date of this document", T.DATE),
    f("cause_of_action", "Cause of action asserted by the filing party", T.STATEMENT, semantic=True),
    f("allegations", "Claims attributed to the filing party, not established findings", T.STATEMENT, multiple=True, semantic=True),
    f("relief_requested", "Relief requested rather than granted", T.STATEMENT, multiple=True, semantic=True),
    f("interim_relief_requested", "Interim relief requested", T.STATEMENT, multiple=True, semantic=True),
    f("impugned_orders", "Orders challenged in the filing", T.REFERENCE, multiple=True),
    f("annexures", "Explicit annexure references", T.REFERENCE, multiple=True),
    f("patent_numbers", "Patent identifiers cited in the filing", T.IDENTIFIER, multiple=True),
), "court_document")
STATUTE = Schema("statute", "legislation", (
    f("short_title", "Official short title"), f("long_title", "Official long title"),
    f("instrument_number", "Number assigned to this instrument", T.IDENTIFIER),
    f("instrument_year", "Year of this instrument"),
    f("enactment_date", "Explicit enactment date", T.DATE),
    f("assent_date", "Explicit assent date", T.DATE),
    f("publication_date", "Explicit publication date", T.DATE),
    f("commencement_date", "Explicit commencement date", T.DATE),
    f("territorial_extent", "Express territorial extent"),
    f("defined_terms", "Explicit statutory definitions", multiple=True),
    f("amendments", "Instruments explicitly amended", T.REFERENCE, multiple=True),
    f("repeals", "Instruments explicitly repealed", T.REFERENCE, multiple=True),
), "common")
CORRESPONDENCE = Schema("correspondence", "correspondence", (
    f("sender", "Sender as stated"), f("recipient", "Recipient as stated"),
    f("sent_date", "Original date header, not a quoted message date"),
    f("message_id", "Message identifier", T.IDENTIFIER), f("in_reply_to", "Reply identifier", T.IDENTIFIER),
    f("subject", "Subject of correspondence"),
), "common")

_SCHEMAS = (COMMON, COURT, JUDGMENT, AGREEMENT, FILING, STATUTE, CORRESPONDENCE,
    Schema("court_order", "judicial_decision", (), "judgment"),
    Schema("motion", "court_filing", (), "pleading"),
    Schema("amendment", "amendment", (f("amended_agreement", "Agreement being amended", T.REFERENCE),), "agreement"),
    Schema("trust", "estate_and_trust", (), "agreement"),
    Schema("transcript", "supporting_evidence", (f("session_date", "Date of recorded session", T.DATE),), "court_document"),
    Schema("notification", "government_instrument", (
        f("notification_number", "Identifier of this notification", T.IDENTIFIER), f("department", "Issuing department"),
        f("publication_date", "Publication date", T.DATE), f("effective_date", "Explicit effective date", T.DATE),
        f("gazette_reference", "Gazette identifier", T.REFERENCE), f("parent_act", "Enabling act", T.REFERENCE),
        f("enabling_provisions", "Enabling statutory provisions", T.REFERENCE, multiple=True),
        f("subject", "Notification subject"), f("affected_entities", "Entities explicitly affected", T.ENTITY, multiple=True),
        f("instructions", "Operative instructions", T.STATEMENT, multiple=True, semantic=True),
        f("superseded_instruments", "Instruments explicitly superseded", T.REFERENCE, multiple=True),
    ), "common"),
    Schema("affidavit", "sworn_statement", (
        f("deponent", "Person making the sworn statement", T.ENTITY), f("deponent_role", "Capacity of deponent"),
        f("case_number", "Associated case identifiers", T.IDENTIFIER, multiple=True),
        f("sworn_statements", "Statements attributed to the deponent", T.STATEMENT, multiple=True, semantic=True),
        f("verification", "Verification clause"), f("execution_place", "Place of execution"),
        f("execution_date", "Date of execution", T.DATE), f("attesting_authority", "Attesting authority", T.ENTITY),
        f("exhibits", "Referenced exhibits", T.REFERENCE, multiple=True),
    ), "common"),
    Schema("legal_notice", "correspondence", (
        f("notice_date", "Date of this notice", T.DATE), f("represented_party", "Party on whose behalf notice is sent", T.ENTITY),
        f("demands", "Demands asserted by sender", T.STATEMENT, multiple=True, semantic=True),
        f("amount_demanded", "Explicit monetary demand", T.MONEY, multiple=True),
        f("response_deadline", "Explicit deadline or response condition", T.STATEMENT),
        f("allegations", "Allegations attributed to sender", T.STATEMENT, multiple=True, semantic=True),
        f("statutory_references", "Cited legal provisions", T.REFERENCE, multiple=True),
    ), "correspondence"),
    Schema("lease", "contract", (
        f("property_address", "Address of leased property"), f("monthly_rent", "Explicit monthly rent", T.MONEY),
        f("security_deposit", "Express security deposit", T.MONEY), f("rent_escalation", "Stated escalation terms", T.STATEMENT, semantic=True),
    ), "agreement"),
    Schema("nda", "contract", (
        f("disclosure_purpose", "Stated purpose of disclosure"), f("confidential_information", "Definition of confidential information"),
        f("confidentiality_period", "Stated confidentiality duration", T.DURATION),
    ), "agreement"),
    Schema("writ_petition", "court_filing", (), "pleading"),
    Schema("unknown", "other", (), "common"),
)
REGISTRY = MappingProxyType({schema.key: schema for schema in _SCHEMAS})
if len(REGISTRY) != len(_SCHEMAS):
    raise ValueError("Duplicate schema keys")


def resolve_fields(key: str) -> tuple[Field, ...]:
    """Resolve inherited fields in stable order; reject cycles and duplicate keys."""
    fields = {}
    chain = []
    while key is not None:
        if key in chain:
            raise ValueError(f"Schema inheritance cycle: {key}")
        chain.append(key)
        key = REGISTRY[key].parent
    for key in reversed(chain):
        for field in REGISTRY[key].fields:
            if field.key in fields:
                raise ValueError(f"Duplicate inherited field: {field.key}")
            fields[field.key] = field
    return tuple(fields.values())


# Validate contracts at import rather than discovering invalid definitions during a job.
for _key in REGISTRY:
    resolve_fields(_key)
