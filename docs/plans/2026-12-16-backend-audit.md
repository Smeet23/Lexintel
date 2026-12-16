# Backend and worker audit (2026-12-16)

## The use case the backend has to serve

- A small team uploads a matter: up to 20 files (PDF, DOCX, TXT; judgments, agreements, filings, notifications), up to 250 pages each.
- They want to read and search the files quickly, see typed metadata with evidence, and ask questions answered with verified quotes.
- It runs on one Azure VM (2 vCPU, 3.8 GB RAM + swap), shared with Pipe Quality, usually stopped to save cost.
- Constraints: no paid model usage; every LLM call goes through the signed-in Codex CLI on the host; everything else is local.

What matters most for that use case, in order: **time from upload to searchable**, **memory on the VM**, **robustness to restarts**, **less code to maintain**. Throughput at scale does not matter.

## What is already right (keep)

- Postgres as the job queue: `FOR UPDATE SKIP LOCKED`, leases with a token and expiry, heartbeat renewal, backoff. No broker needed.
- Parsing in a killable subprocess with secrets stripped from its environment.
- Every dependency degrades instead of failing: BM25 when the ranker is down, retrieval-only when Codex is down, rule-only metadata when the model is down.
- Quote verification for answers and metadata.
- Retrieve in a short transaction, call the model with no transaction open.

## Findings, by value

### 1. The Codex metadata step blocks every document from becoming searchable (high)

The worker runs parse → model metadata (`metadata.service.enrich`, 30 to 90 s, up to 2 × 240 s) → save. The artifact, and therefore search, appears only after the model returns. There is one serial worker, so in a 20-file matter the last file waits behind roughly 20 model runs.

The same model step also runs a second way: **Re-extract** runs it as a FastAPI `BackgroundTask` in the API process (`metadata/tasks.py`). That is not durable. An API restart mid-run leaves `extraction.status = "running"` forever, and the UI keeps polling it every 4 s.

**Change:** publish the artifact right after parsing, with rule metadata, so the document is searchable in seconds. Run model extraction as a second durable phase in the worker, after all pending parses. Re-extract enqueues that phase instead of running a background task. One code path, safe across restarts, `merge_model_metadata` reused as the merge step.

### 2. Paid indexing is dead weight (high, simplification)

`ingestion/indexing.py` and `ingestion/embeddings.py` (OpenRouter Voyage 4, 1024-dim), the `document_chunks` and `embedding_cache` tables, the `embedding_requests` and `embedding_tokens` columns, the `awaiting_index` status, `LEXINTEL_PAID_INDEXING`, `OPENROUTER_API_KEY(_FILE)`, and the key handling in the worker.

Search never reads `document_chunks`. Search uses BM25 plus the local E5 vectors. Paid usage is off by policy, so every successful document ends as `awaiting_index` with error code `embedding_key_missing`, and the UI relabels that "Parsed" to hide it. The normal success path looks like a stalled job.

**Change:** delete it. A job ends `ready` or `ready_with_warnings` after parsing. Statuses become `queued → parsing → ready`, plus `retrying`, `failed` and `cancelled`. About 250 lines of backend, two tables, two columns, one status and three env variables go away, and the UI loses a special case.

### 3. Every hot query decompresses the whole artifact, including a box per character (high, performance)

`parsed_documents.artifact` is one JSONB value that holds the pages with a bounding box for every character. Measured on a 7-page PDF: **668 KiB of boxes against 20 KiB of text**, about 95 KiB per page. A 200-page judgment carries about 19 MB.

Postgres must load and decompress the whole value to read any field of it. That covers:

- the document list, which reads about 8 fields per row and which the UI polls every 10 s from two hooks;
- each search result and each hybrid candidate (`artifact -> 'chunks' -> n`);
- metadata views.

The boxes are only read at parse time and by `rebuild` and metadata evidence.

**Change:** keep the light part (profile, sections, chunks, references, warnings) in `artifact`. Move the heavy part (pages with boxes, layout blocks, tables) to its own column. Postgres stores large columns out of line, so queries that never name the heavy column never load it. `get_artifact` joins them for the full artifact route, rebuild and metadata.

### 4. The ranking service ships the whole parser image (medium, memory and disk)

Compose builds `ranking` from the `worker` target, so it carries LibreOffice, Tesseract, Docling and torchvision just to run E5-small and MiniLM. Its torch runtime sits beside the worker's on a 3.8 GB VM.

**Change:** give it its own slim image target (CPU torch, transformers, tokenizers only). Keep it a separate service: putting the models in the API would only move the memory and make the API image heavy.

### Smaller items (do only if touched anyway)

- No connection pool: every DB call opens a new connection, including lease checks. Cheap at this scale; add `psycopg_pool` to the API only if latency shows it.
- Hybrid search returns 503 and falls back to BM25 for a whole matter while any one of its passages is unindexed. Acceptable; it stops once indexing catches up.
- The ranking service polls for unindexed passages every 2 s with an anti-join over all passages. Fine at this corpus size.

## Not worth changing

- Replacing the Postgres queue with Celery, Redis or a hosted queue: more moving parts, no gain at this scale.
- LISTEN/NOTIFY instead of 1 s polling: saves nothing that matters.
- Merging the two date parsers or the two quote normalizers: documented as deliberate; merging changes results.

## Proposed order

1. Remove paid indexing. Shrinks the surface and the status machine before anything else touches it.
2. Split heavy artifact storage into its own column.
3. Move model metadata off the critical path into a durable second phase.
4. Slim ranking image.

Each step is its own PR with a migration where needed, measured before and after: time from upload to searchable for a 20-file matter, document list latency, container memory.
