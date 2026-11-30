# Metadata extraction: review and final implementation plan

Status: agreed scope for v1. This narrows `legal-document-intelligence.md`, which stays as the long-term reference.

## 1. Review of the proposed design

### Keep

- **The schema defines what we extract, not the model.** Every document type has a fixed list of fields with descriptions and exclusions ("decision date, not dates of cited judgments").
- **Every value carries evidence.** We keep `{value, status, method, sources}` with exact page spans, which is already what `structure.py` produces and what the UI can link to.
- **Statuses.** `found`, `not_found`, `ambiguous`, `conditional` and `unreadable` are useful and already exist. `conflicting` and `not_applicable` are worth adding.
- **Rules first, model for the rest.** Regex stays where it is reliable (dates, case numbers, citations, `Subject:` headers).
- **Measure before choosing.** Establish the regex baseline first.
- **Backwards compatibility.** `profile.type`, legacy field keys and `jurisdiction` stay, because `api.py` reads them for listing and amendment linking.

### Change

| Problem | Why it matters | Decision |
| --- | --- | --- |
| 17 schemas and ~110 fields, including `findings`, `reasoning`, `arguments`, `obligations`, `issues` | These are summaries, not metadata. A quote match cannot verify them, they cost the most to extract, and they are where a model is most likely to be confidently wrong. | v1 covers **factual fields only**. Semantic fields move to phase 2 as cited summaries, kept separate from metadata. |
| The registry has schemas (lease, NDA, writ petition, notification, affidavit, legal notice, court order) that the classifier can never output | These schemas are never used. Every notification is labelled `unknown` today. | The classifier and the registry share one list of types. A type is added to the registry only when the classifier can output it and the evaluation set has examples of it. |
| `bind_schema` writes every unextracted field into every artifact as `not_evaluated` | Each stored document grows by dozens of empty entries, and changing a schema would mean rewriting old rows. | Store only the fields that were searched. The API serves the schema separately (`GET /schemas/{key}`), and the UI works out which fields are missing. |
| Classification is first-match on a title regex, mostly US patterns (`COMPLAINT`, `MOTION`, `UNITED STATES DISTRICT COURT`) | Indian documents (high court captions, writ petitions, Gujarat notifications, affidavits, legal notices) fall through to `unknown`. | Use scored rules with Indian patterns, with Codex as the fallback when rules are uncertain. |
| Targets such as "type F1 ≥ 95%, field precision ≥ 98%" | We have 2 test matters and 49 Gujarat PDFs and no judgments, so there is nothing yet to measure these targets on. | Build a small labelled set first; set targets after the baseline. |
| A "provider-independent model layer" with a local-vs-Codex comparison | You have ruled out local models, and Codex is the only LLM backend. | Use one extraction call through the existing Codex service. Keep the interface small rather than building a provider framework. |
| Neutral citations and other India/US/UK assumptions are mixed into generic fields | Different jurisdictions need different patterns. | Rules are keyed by type. Jurisdiction stays a separate field taken from the court or authority, never guessed from the language. |
| Unrelated change: the `lxml` import was moved inside `_render_docx` | It's harmless and lets the text-only tests run without lxml. | Keep it, but put it in its own commit. |

## 2. What v1 delivers

When a document is uploaded, LexIntel:

1. **Detects its type**, with the evidence and whether rules or the model decided it.
2. **Extracts a fixed set of factual fields for that type**, each with its page evidence.
3. **Shows them in a Details panel.** Clicking a field jumps to its source, and the lawyer can correct the type or a value.
4. **Lets the lawyer filter the matter's documents** by type, date and party.

## 3. Taxonomy (v1)

Every type below has a classifier rule, a schema and evaluation examples.

| Type | Subtypes (optional) | Typical source |
| --- | --- | --- |
| `judgment` | `judgment`, `order` | SC/HC/district court decisions |
| `pleading` | `writ_petition`, `plaint`, `complaint`, `written_statement`, `appeal`, `application` | Court filings |
| `motion` | — | Existing US fixtures |
| `affidavit` | — | Sworn statements |
| `agreement` | `lease`, `nda`, `service`, `employment`, `loan` | Contracts |
| `amendment` | — | Addenda (existing) |
| `trust` | `trust_deed`, `will` | Estate documents (existing) |
| `statute` | `act`, `rules`, `regulation` | India Code / Gujarat corpus |
| `notification` | `notification`, `circular`, `resolution` | Gazette / department notifications |
| `legal_notice` | — | Demand notices and replies |
| `correspondence` | `letter`, `email` | Existing |
| `transcript` | — | Existing |
| `unknown` | — | Valid answer; never forced |

In v1, subtypes only change which extra fields are extracted (for example, rent for a lease). Mixed bundles (a petition with annexures) are classified by the primary document, meaning the first 2 pages. Splitting bundles into parts is a later step.

## 4. Fields (v1)

**Common, for every type:** `title`, `document_date` (the main date for this type, used for sorting and timelines), `parties` (name and role), `jurisdiction`, `issuing_authority`, `document_identifiers`, `language`.

| Type | Type-specific fields |
| --- | --- |
| judgment | `court`, `case_number`, `case_title`, `neutral_citation`, `judges`, `decision_date`, `counsel`, `disposition` (short outcome: allowed / dismissed / partly allowed / disposed / remanded), `lower_court_decisions`, `statutes_cited` |
| pleading / motion | `court`, `case_number`, `filing_date`, `relief_sought` (list of short quoted prayers), `impugned_orders`, `statutes_cited`, `annexures`, `patent_numbers` (existing) |
| affidavit | `deponent`, `deponent_role`, `case_number`, `court`, `execution_date`, `execution_place`, `attesting_authority`, `exhibits` |
| agreement / amendment / trust | `agreement_date`, `effective_date`, `expiration_date`, `term`, `signatories`, `governing_law`, `forum`, `consideration`, `defined_terms` (existing), `amended_agreement` (amendment only) |
| ↳ lease | `property_address`, `rent`, `security_deposit`, `lock_in_period` |
| ↳ nda | `confidentiality_period`, `disclosure_purpose` |
| ↳ employment | `designation`, `compensation`, `notice_period` |
| ↳ loan | `principal`, `interest_rate`, `security` |
| statute | `short_title`, `act_number`, `act_year`, `enactment_date`, `commencement_date`, `territorial_extent`, `amends`, `repeals` |
| notification | `notification_number`, `department`, `notification_date`, `effective_date`, `parent_act`, `enabling_provisions`, `gazette_reference`, `subject`, `supersedes` |
| legal_notice | `sender`, `recipient`, `on_behalf_of`, `notice_date`, `subject`, `amount_demanded`, `response_deadline`, `statutes_cited` |
| correspondence | `sender`, `recipient`, `sent_date`, `subject`, `message_id`, `in_reply_to` (existing) |
| transcript | `court`, `case_number`, `session_date`, `witness` |

Rules for every field:

- **Every value must be backed by a verbatim quote from the document.** `disposition` and `relief_sought` are short labels or quoted prayers, not free-form summaries.
- **Typed values:** dates are ISO, keeping the raw text. Money is `{amount, currency, raw}`. Durations are `{value, unit, raw}`. Parties are `{name, role}`.

## 5. Pipeline

```mermaid
flowchart TD
  Parse[parse_document: text / OCR / layout] --> Rules[Rule classifier: scored, with evidence]
  Rules --> Structure[build_structure + chunks]
  Structure -->|uncertain or unknown type| ModelClass[Codex classify: first 2 pages, enum output]
  ModelClass -->|type changed: rebuild chunks| RuleFields
  Structure --> RuleFields[Rule field extraction]
  RuleFields --> Context[Select passages: first 3 pages, last 2 pages, headings matching the field's sections]
  Context --> ModelFields[Codex extract: JSON schema generated from the registry, one call per document]
  ModelFields --> Verify[Verify each quote against page text, map to spans, normalize]
  Verify --> Store[profile.metadata + profile.extraction]
  Store --> Index[Existing indexing]
```

### Classifier

- Each rule adds weighted points to a type: title patterns, caption patterns (`IN THE HIGH COURT OF`, `WRIT PETITION (CIVIL) NO.`), structural signals (prayer clause → pleading; `CORAM` / `JUDGMENT` / `pronounced` → judgment; `NOTIFICATION No.` + `Gazette` → notification; `solemnly affirm` / `deponent` → affidavit; `under instructions from my client` → legal notice).
- **Confident** means the top score is at least the threshold and at least the margin ahead of second place; then rules decide. Otherwise Codex gets the first 2 pages and the list of types, and must answer with `{type, subtype, quote}`. Its quote must verify against the text, or the result is `unknown`.
- The result is stored as `profile.classification = {type, subtype, method: rule|model|user, evidence, alternatives}`. `profile.type` stays as before.
- The parser subprocess stays offline and uses rules only. The Codex classification runs in the worker step after parsing.
- **Changing the type rebuilds structure and chunks from the stored pages before indexing**, so judgment chunking stays correct. A model change and a user correction take the same path; a user correction also triggers re-indexing.

### Field extraction

- **Rules run first** and keep their `method: "rule"` values.
- **One Codex call per document** covers the fields that rules didn't settle. The call gets:
  - the field definitions from the registry (key, description, exclusions, value type, single or multiple),
  - numbered passages,
  - an output schema where every item is `{value, quote, passage}`.
- **Prompt safety:** the document text is framed as data, and the instructions say to ignore any instructions inside it.
- **Verifier:** each quote must appear in its passage after whitespace and OCR-hyphen normalization, and is mapped back to page spans.
  - A quote that can't be found makes the field `not_found` with `rejected: "unverified_quote"`.
  - A rule value and a model value that disagree make the field `conflicting`, and both are kept.
  - Values are normalized (dates, money, case numbers).
- **Where it runs:** the worker calls a new `/extract` endpoint on the existing host Codex service (`LEXINTEL_ANSWER_URL`), after parsing and before indexing.
  - If Codex is unavailable or times out, the document still finishes with rule fields only and `extraction.status = "partial"`. Extraction never blocks ingestion.
- **Provenance:** stored as `profile.extraction = {schema_key, schema_version, extractor_version, model, ran_at, status}`. Re-extraction runs from the stored artifact without re-parsing.

## 6. Storage and API

- **No new tables in v1.** Everything lives in `parsed_documents.artifact` (JSONB).
  - Add an expression index on `profile.type` and the primary `document_date` for filters.
- **Corrections:** a corrected field gets `method: "user"`, keeps the original value in `previous`, and records `corrected_at`.
  - Re-extraction never overwrites `method: "user"` fields.
- **Endpoints:**
  - `GET /schemas`, `GET /schemas/{key}`: field definitions for the UI. The registry is the single source of truth.
  - `PATCH /matters/{m}/documents/{d}/metadata`: correct the type or a field.
  - `POST /matters/{m}/documents/{d}/metadata/rerun`: queue re-extraction.
  - `GET /matters/{m}/documents?type=&date_from=&date_to=&party=`: filters.

## 7. UI

- **Document Details panel:**
  - type badge (with "auto" or "corrected"),
  - key fields grouped as Identity / Parties / Dates / Court or Terms / References,
  - a status chip on fields that are not found, ambiguous or conflicting,
  - clicking a value opens the viewer at the evidence span.
- **Edit controls:** a type dropdown, and an inline edit for each field.
- **Matter documents list:** a type column, a date column and filter chips.

## 8. Evaluation

The gold set lives at `apps/api/tests/fixtures/metadata_gold/` as `{file, type, subtype, fields{key: value}}`.

| Source | Count | Labels |
| --- | --- | --- |
| Gujarat corpus | 49 acts / notifications | `type`, title, date and department come almost free from `gujarat_index.csv`; check by hand |
| Existing test matters | 2 (complaint, trust) | Hand-label |
| Indian judgments and orders (Supreme Court / Gujarat HC, public) | 15 | Hand-label court, case number, judges, date, disposition |
| Agreements (CUAD samples plus Indian lease/NDA templates) | 10 | Hand-label |
| Affidavits, legal notices, writ petitions (public samples) | 10 | Hand-label |

- **Metrics:** reported per type and per field: type accuracy and confusion matrix, field precision / recall / exact-match, quote verification rate, `unknown` rate, Codex calls, and seconds per document.
- **Runs:** (a) the current regex, (b) new rules only, (c) rules + Codex. These are written to `docs/metadata-eval.md`, and regressions run in tests from the rules-only path.
- **Targets** are set after run (a). The only fixed requirement is **100% of stored spans resolving to the exact page text**.

## 9. Build order

Each milestone ends with tests passing and a commit.

1. **Contract cleanup.**
   - Trim the registry to the v1 taxonomy and fields.
   - Add the `conflicting` and `not_applicable` statuses and typed value helpers.
   - Remove the `not_evaluated` padding and add `GET /schemas`.
2. **Gold set and baseline.**
   - Collect and label documents, write the eval runner, and record the regex baseline.
3. **Rule classifier v2.**
   - Scored rules with Indian patterns and subtypes, plus `profile.classification`. Re-run the evaluation.
4. **Rule field extractors** for the new types: notification, statute, judgment (Indian captions), affidavit and legal notice.
5. **Codex classify and extract.**
   - Add the `/extract` endpoint, context selector, schema-to-JSON-Schema generator and verifier.
   - Add the worker step with fallback to partial. Re-run the evaluation and compare.
6. **API and UI.**
   - Details panel, evidence jump, corrections, rerun, filters.
7. **Backfill** existing parsed documents, then update the README and `legal-document-intelligence.md`.

### Later (not v1)

- Semantic summaries as cited claims: findings, obligations, reasoning.
- Splitting bundles into their component documents.
- Matter timeline from `document_date` and the event dates.
- Cross-document links: the judgment under appeal, the agreement being amended, the act behind a notification.
