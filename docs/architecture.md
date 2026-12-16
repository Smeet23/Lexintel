# Architecture

LexIntel turns the files of a legal matter into searchable, cited text and typed metadata, and answers questions about them with quotes it has checked against the source.

## Processes

```
apps/web (Next.js, :3000) ──HTTP──► api (FastAPI, :8000) ──► Postgres 17 (pgvector, pg_textsearch BM25)
                                      │                        ▲   ▲
                                      ├──► ranking (:8001) ────┘   │   local E5 embeddings + MiniLM reranker
                                      └──► codex (:8002, host) ◄───┼── answers and metadata, via `codex exec`
                                    worker ── polls ingestion_jobs ┘   parse → metadata → publish
                                    migrate ── one-shot, applies SQL migrations before the others start
```

| Process | Entry point | Runs in |
| --- | --- | --- |
| API | `lexintel.http.app:app` | Compose `api` |
| Ingestion worker | `python -m lexintel.ingestion.worker` | Compose `worker` (LibreOffice, Tesseract, Docling) |
| Ranking service | `lexintel.ranking.service:app` | Compose `ranking` |
| Answer service | `lexintel.codex.service:app` | The host (`pnpm dev:answer`), because it uses the signed-in Codex CLI |
| Migrations | `python -m lexintel.db.migrate` | Compose `migrate`, or `pnpm db:migrate` |
| Scraper | `python -m lexintel.scraper.sci` | `pnpm scrape` |

## Backend: `apps/api/src/lexintel`

| Package | What belongs there |
| --- | --- |
| `http/` | The FastAPI app (`create_app`), the error handler and the shared response-model bases. `export_openapi` writes the schema for the frontend. |
| `matters/`, `documents/`, `chat/` | One feature each. `routes.py` handles HTTP only, `queries.py` holds the feature's SQL, `schemas.py` its request and response models. `documents/files.py` stages and stores uploads; `chat/service.py` runs retrieve, generate and record; `chat/grounding.py` builds the prompt and verifies quotes. |
| `metadata/` | Document types and fields (`registry`), rule classification (`classifier`), rule extraction (`captures`, then `rules`), model extraction with quote verification (`extractor`, `verify`), normalization, corrections (`service`), its routes, queries and the `backfill` command. |
| `parsing/` | Turning a file into an artifact: PDF text and OCR (`native_pdf`, `pdf_pages`), layout (`layout`), the parse subprocess (`pipeline`), sections, chunks and references (`structure`), shared text helpers (`text`). |
| `ingestion/` | The worker loop (`worker`), and job leasing, status and publication SQL (`jobs`). |
| `search/` | BM25 and hybrid retrieval over a matter's passages. |
| `ranking/`, `codex/` | The two separate services and their models. |
| `scraper/` | The Supreme Court judgment scraper and its R2 storage. |
| `db/` | The connection, the migration runner and the numbered migrations. |
| `config.py`, `errors.py` | Settings read from the environment on first use; domain errors the HTTP layer maps to status codes. |

### Rules that keep it organized

- **Routes do HTTP only.** They parse the request, call a query or service function, and return the result. SQL lives only in `queries.py` modules, in `ingestion/` and `ranking/`, and in `search/retrieval.py`.
- **The domain does not import FastAPI.** It raises `lexintel.errors` (`NotFound`, `Conflict`, `Invalid`, …). `http/app.py` turns them into the same `{"detail": …}` responses `HTTPException` produced.
- **Dependencies point one way.** `parsing` uses `metadata`; `metadata` never imports the parsing pipeline. The entry points that need both (the worker, metadata routes and tasks, backfill) pass `parsing.pipeline.rebuild` in.
- **Every JSON route declares a response model.** Models built from table columns forbid undeclared fields, so a mismatch fails the contract test. Models over JSON read back from storage accept extra fields from older rows. `tests/test_routes.py` keeps a snapshot of the routes and checks that each one is typed.
- **Imports are absolute** (`from lexintel.x import y`), and no module imports another module's private (`_name`) members.

## Data

| Table | Written by | Holds |
| --- | --- | --- |
| `matters` | API | A matter's name |
| `documents` | API (upload), worker (preview path) | One uploaded file; unique per matter and SHA-256 |
| `ingestion_jobs` | API (queue, retry, cancel), worker (lease, status) | One job per document: status, attempts, lease, errors |
| `parsed_documents` | Worker, metadata corrections and backfill | The artifact: pages, profile and metadata, sections, chunks, references, warnings |
| `lexical_passages` | Trigger on `parsed_documents` | The chunks' search text, BM25-indexed |
| `local_passage_vectors` | Ranking service | Local E5 vectors for hybrid search |
| `conversations`, `matter_queries` | Chat | Questions, answers and the sources and verified citations saved with them |
| `schema_migrations` | Migration runner | Applied migration versions |

An ingestion job moves `queued → parsing → extract_queued → extracting → ready` (or `ready_with_warnings`). Parsing publishes the artifact with rule metadata; model metadata (Codex) is a second phase on the same row, claimed only when no parse work is waiting, so uploads never queue behind the model. Re-extract and type corrections set the job back to `extract_queued`. Without a model the job goes straight from `parsing` to `ready`. Publishing the artifact fills `lexical_passages` through a trigger, so the document is searchable at once; the ranking service adds its local vectors in the background, and search uses BM25 alone until they exist. A metadata correction that changes the passages rewrites the artifact in place, and the same trigger and cascade refresh search. Failures retry with backoff up to three attempts (`retrying`), then `failed`; `cancelled` is set by the user.

## Frontend: `apps/web/src`

| Path | What belongs there |
| --- | --- |
| `app/` | Routes only: the landing page, dashboard, matters list and matter workspace. Pages compose feature components. |
| `features/<feature>/` | `api.ts` (HTTP calls), `hooks.ts` (React Query), and the feature's components. `chat/use-chat-session.ts` holds the Ask AI state; `chat/citations.ts` maps API sources to citations. |
| `components/ui`, `components/layout`, `components/common` | shadcn primitives, the app shell (sidebar, top bar), and shared building blocks (tables, headers, error states). |
| `lib/api/` | The axios client and the API types generated from the backend (`schema.d.ts`), named in `types.ts`. |
| `lib/query-keys.ts` | React Query cache keys; everything about a matter is under `["matters", id]`. |

## Common changes

- **A route or response field:** change the route and its model in `schemas.py`, run `pnpm gen:api`, and fix what the type checker reports. Update `tests/routes.txt` with `python -m tests.test_routes` when a route is added or removed. CI fails if the generated types are stale.
- **A schema change:** add `apps/api/src/lexintel/db/migrations/000N_<what>.sql`. Never edit an applied migration.
- **A document type or field:** add it to `metadata/registry.py`, then the rules or captures that fill it, and measure with `benchmarks/metadata_eval.py`.

## Known overlaps, kept on purpose

- `parsing.text.DATE_TEXT`/`iso_date` and `metadata.normalize.DATE_PATTERN`/`parse_date` recognize dates differently: the first reads agreement and caption dates and refuses ambiguous numeric ones; the second handles Indian day-first dates and more formats. Merging them would change extraction results.
- `chat.grounding` and `metadata.verify` both normalize quotes before matching them, with different rules for answers and for metadata values. Merging them would change which citations verify.
- The rule classifier runs twice per new document: once on the text layer to suggest a type before layout, and again with layout blocks. The inputs differ, so the second result is not a duplicate.
