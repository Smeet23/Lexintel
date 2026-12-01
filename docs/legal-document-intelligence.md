# Legal document intelligence: schema-driven metadata extraction

Status: long-term reference. Version 1 is specified in [metadata-extraction-plan.md](metadata-extraction-plan.md) and is implemented; see [metadata-eval.md](metadata-eval.md) for measured results.

## Objective

Automatically identify an uploaded document's legal purpose, select a predefined extraction schema, extract typed facts and legal content, and retain evidence linking every reported value to the original document. The schema, not the language model, defines the product's understanding of a document. This supports matter search, review, timelines, cross-document linking and grounded answers.

## Research basis

- [Akoma Ntoso (OASIS)](https://docs.oasis-open.org/legaldocml/akn-core/v1.0/os/part1-vocabulary/akn-core-v1.0-os-part1-vocabulary.html): separate identity, publication, classification, lifecycle, references and document structure; distinguish source content from editorial annotations. Adopt the concepts, not mandatory XML serialization.
- [CUAD](https://www.atticusprojectai.org/cuad/): 510 commercial contracts, over 13,000 expert-supervised labels across 41 categories; informs contract field definitions and evaluation.
- [Named Entity Recognition in Indian court judgments](https://aclanthology.org/2022.nllp-1.15/): annotated Indian legal entities, useful for judges, parties, courts, case and statute references.
- [Corpus for Automatic Structuring of Legal Documents](https://aclanthology.org/2022.lrec-1.470/) and [LegalSeg](https://aclanthology.org/2025.findings-naacl.63/): rhetorical role segmentation of Indian judgments helps distinguish facts, submissions, reasoning and disposition. LegalSeg contains over 7,000 judgments and 1.4 million sentences.
- [India Code Gujarat enactment index](https://www.indiacode.nic.in/indiacode/handle/123456789/2455/browse?type=dateissued): real act titles, numbers and enactment dates. The adjacent local `gujarat-legal-corpus` contains 49 PDFs and a CSV index for evaluation.
- [Information Extraction for Planning Court Cases](https://aclanthology.org/2024.nllp-1.8.pdf): example of domain-specific structured court information extraction.

## Existing system and gaps

`structure.py` recognizes agreement, amendment, trust, pleading, motion, judgment, statute, transcript, correspondence and unknown using first-match title rules. It extracts selected fields with regex and stores `{value,status,method,sources}`. `pipeline.py` uses native text/OCR, Docling layout, sections, chunks and references; `parsed_documents.artifact` stores JSONB and downstream search uses the existing profile type and fields. Keep source spans, parsing, chunking, retrieval and the existing API contract. Current classification is brittle with missing titles, attachments and subtype distinctions; fields are hardcoded, context and relationships are limited, and held-out metadata accuracy is not yet established.

## Taxonomy

Use family → type → optional subtype; jurisdiction is independent of type. Unknown is a valid outcome and broad families can be identified without asserting a subtype. A file can contain multiple independent components or a primary document with exhibits; classification must not confuse quoted text with the primary document.

| Family | Candidate types / subtypes |
| --- | --- |
| Judicial decision | Judgment, final/interim order, decree, arbitral award |
| Court filing | Petition (writ), plaint, complaint, written statement, appeal, application, motion, reply, rejoinder |
| Sworn statement | Affidavit, declaration, witness statement |
| Contract | Agreement (NDA, service, lease, employment, licence, loan) |
| Amendment | Addendum, supplementary agreement, amendment |
| Legislation | Act, bill, rules, regulation, ordinance |
| Government instrument | Notification, circular, government resolution, gazette |
| Correspondence | Legal notice, demand notice, response, letter, email |
| Property instrument | Sale deed, gift deed, mortgage deed, power of attorney |
| Estate and trust | Will, trust deed, settlement deed |
| Supporting evidence | Invoice, receipt, certificate, bank statement, exhibit, transcript |
| Other | Unknown, mixed bundle |

Start with judgments/orders, agreements, court filings, legislation, notifications, legal notices and affidavits; retain legacy categories and common fallback. Start India-first, but do not infer Indian jurisdiction from English text alone or hardcode regional assumptions in generic schemas.

## Schema design

Four distinct layers: technical properties (file type, pages, OCR status, language); common legal metadata (title, identifiers, parties/roles, jurisdiction, authority, dates and references); type-specific metadata; semantic content (claims, obligations, findings). Derived legal conclusions, such as whether a decision remains good law or a contract was breached, belong in a separate cross-document analysis layer, not verified metadata.

Each schema inherits common fields; subtype schemas extend the parent. A field declares a stable key, description, value type, cardinality, expected source sections, exclusions, evidence requirements and normalization/validation strategy. Version the schema independently from the parsed document artifact. All extraction output must conform to its selected schema. Schema definitions must distinguish not assessed from absent.

| Profile | Fields (in addition to common fields) |
| --- | --- |
| Judgment / order | Case title, case numbers, neutral citation, court, level, bench, judges, author, counsel, parties, decision/reserved/hearing dates, connected cases, lower court decisions, statutes/sections, precedents, disposition, directions, issues, facts, arguments, reasoning, findings |
| Agreement | Agreement number, parties/roles, addresses, signatories, execution/effective/expiration dates, consideration, payment schedule, law/forum, dispute resolution, duration, renewal, termination/notice, obligations, confidentiality, indemnity, liability, schedules, amendments, defined terms |
| NDA | Disclosure purpose, confidential information, confidentiality period |
| Lease | Property, rent, security deposit, escalation |
| Employment | Designation, compensation, probation, notice |
| Loan | Principal, interest, repayment, security |
| Service | Scope, deliverables, service levels |
| Court filing | Court, case number, filing date, parties, counsel, cause of action, events, provisions invoked, allegations, relief/interim relief, impugned orders, annexures |
| Legislation | Short/long title, instrument number/year, jurisdiction, authority, enactment/assent/publication/commencement dates, territorial extent, chapters/sections, definitions, amendments, repeal, schedules |
| Notification | Number, department, authority, publication/effective dates, gazette, parent act/enabling provisions, subject, affected entities, instructions, superseded instruments |
| Affidavit | Deponent, role, proceeding, case number, sworn statements, verification, execution place/date, attestation, exhibits |
| Legal notice | Sender, recipient, represented party, type/date, subject, allegations, demands, amount, response deadline, provisions, related agreements/events |

Example definition: `decision_date` is the date of delivery of the current judicial decision (single ISO date; look in preamble and signature block; exclude dates of cited cases, hearings and impugned orders). Do not extract a date merely because it appears nearby.

## Output contract

An illustrative field in a fictional lease:

```json
{
  "schema_version": "1.0",
  "document_type": "agreement",
  "document_subtype": "lease",
  "metadata": {
    "effective_date": {
      "value": "2025-01-01",
      "raw_value": "1st January, 2025",
      "status": "found",
      "method": "model_extraction",
      "sources": [{"page_number": 2, "start": 120, "end": 156,
                   "text": "effective from the 1st January, 2025"}]
    },
    "monthly_rent": {
      "value": {"amount": 25000, "currency": "INR", "frequency": "monthly"},
      "status": "found",
      "sources": [{"page_number": 3, "text": "monthly rent of INR 25,000"}]
    },
    "expiration_date": {"value": null, "status": "not_found", "sources": []}
  }
}
```

Illustrative spans are not actual parsed-document coordinates. Production spans must resolve to exact page offsets and source text, including each individual item in repeated fields. Keep the original text and normalized value. Store model/extractor and schema versions, input document version, method and review history.

| Status | Meaning |
| --- | --- |
| found | Supported value extracted |
| not_found | Field searched, no value located |
| ambiguous | Multiple plausible interpretations |
| conflicting | Inconsistent supported values |
| conditional | Depends on an event/condition |
| unreadable | Relevant source cannot be reliably read |
| not_applicable | Field does not apply |
| not_evaluated | Field has not been searched |

Do not treat a conditional duration as a known date; distinguish party allegations from judicial findings; retain competing values and evidence. Model confidence is not calibrated probability. Only automate thresholds after measuring them on held-out data.

## Extraction architecture

```mermaid
flowchart TD
  Upload --> Parse[Existing OCR/text/layout parser]
  Parse --> Classify[Rules plus contextual classifier]
  Classify --> Select[Versioned schema registry]
  Select --> Context[Field-aware passages and coverage]
  Context --> Extract[Rules / model constrained extraction]
  Extract --> Verify[Typed validation and evidence verification]
  Verify --> Store[Versioned structured profile]
  Store --> Search[Filters and retrieval]
  Store --> UI[Review and source navigation]
  Store --> Timeline[Matter relationships and timeline]
```

1. Parse once using existing native/OCR/Docling pipeline. Preserve source coordinates and layout.
2. Classify from headings, opening passages, captions, structure and signatures; use rules as a baseline and contextual models for uncertain cases. Return evidence, alternatives, unknown/abstention and component boundaries.
3. Select the schema and inherit common fields. Generate constrained output from the registry; field descriptions guide extraction.
4. Select relevant text: preamble for parties and courts, signature block for dates/judges, clauses for governing law, conclusion for disposition, schedules for payment. Use broader coverage or section-by-section passes for exhaustive lists; top-k search alone cannot establish completeness. Extraction must work before paid indexing.
5. Use deterministic rules for reliable patterns and a provider-independent structured model for context/relationships. Compare existing Codex service and local models on approved public test documents; production provider choice and confidentiality policy remain decisions. Treat document text as data, not instructions.
6. Validate JSON shape, type, cardinality, exact source spans and field semantics. Reject unsupported claims; normalize dates, monetary amounts/currencies, court identifiers and statutory references while retaining raw values. Exact quote matching does not establish semantic support.
7. Persist run provenance and review corrections; allow metadata reprocessing independently of OCR. If type changes, rebuild dependent sections/chunks and refresh retrieval records as needed.

## Storage, API and UI

Use existing PostgreSQL JSONB first, with separate extraction version and eventual immutable extraction runs. Preserve current `profile.type` and legacy metadata keys while introducing the canonical taxonomy. Index frequently filtered normalized fields once query patterns are established. Avoid duplicating schema definitions across API, frontend and prompts. Pydantic/JSON Schema can validate model responses; a declarative registry is the source of truth (initially Python, permitting later serialization without adding a YAML dependency).

Implemented as `lexintel/metadata/`: `registry` (types and fields), `classifier`, `captures` and `rules` (rule extraction), `extractor` (model extraction with quote checks), `normalize`, `verify`, and `service` (corrections and merging). `parsing/structure.py` keeps section and chunk building.

The document panel will show classification, key fields, people, dates, references, clauses and review states, and navigate to exact page evidence. Users can correct classification and values with auditable provenance. Metadata filters can combine court, date, party, document type and cited law with hybrid retrieval. Matter-level timelines, citation graphs, amendment links and obligation/deadline tracking are downstream uses, not assertions made by metadata alone.

## Evaluation

Establish the current regex baseline before choosing a model. Use public judgments, court orders, filings, CUAD contracts, India Code PDFs/index, existing fixtures and new human-annotated reference examples. Check dataset licenses before redistribution or training. Label field values, roles, evidence boundaries and absent/ambiguous states. Split by source/template/document family to avoid near-duplicate leakage. Measure born-digital and scanned documents separately; compare rules, model-only, hybrid and verified hybrid. Track latency, cost, coverage, abstention, per-type errors and wrong-subject extractions. External catalog metadata is separate evidence from text in the uploaded document.

Initial engineering targets, not measured results: family macro F1 ≥95%, type macro F1 ≥90%, critical field precision ≥98%, recall ≥85%, source span validity 100%, output validation 100%. Report denominators, per-class results and coverage so abstention cannot inflate precision.

## Current implementation

Version 1 is implemented as specified in [metadata-extraction-plan.md](metadata-extraction-plan.md):
- 12 document types plus `unknown`;
- factual fields only;
- a scored rule classifier with model fallback;
- model extraction, with each value checked against a verbatim quote;
- corrections, re-extraction, filters and a backfill command.

Semantic fields (findings, reasoning, obligations), bundle splitting and cross-document relationships remain roadmap items.

## Roadmap

1. Define taxonomy, typed field definitions, versioned schema registry and backwards-compatible profile binding. Add regression tests.
2. Establish labeled evaluation slices and measure existing classification/extraction; improve classifier using evidence, abstention, subtype and bundle handling.
3. Implement context selection, provider interface, typed structured extraction, normalization and semantic evidence verification.
4. Compare alternatives on held-out datasets and select provider/model based on accuracy, cost, latency and privacy.
5. Integrate independent metadata jobs, versioned persistence and repeatable backfill; ensure classification-dependent chunk updates stay consistent.
6. Expose document metadata review, source links, corrections and search filters.
7. Expand schemas and build cross-document relationships and timelines.

Do not claim support for a schema just because it is registered: classification, field extraction, verification and benchmark coverage are separate capabilities.
