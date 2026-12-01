# Structure Cleanup Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Give LexIntel a clean, layered structure: a backend organized by feature with SQL, HTTP and business logic separated; versioned database migrations; a frontend that only shows what the backend supports, with API types generated from the backend; and tooling (lint, format, CI) that keeps it that way. Behaviour must not change.

**Architecture:** The work is mostly mechanical moves, each guarded by a check that proves behaviour is unchanged:
- the backend test suite;
- a snapshot of the API's routes;
- the rules-only metadata evaluation numbers;
- a final end-to-end run in the browser.

There is one deliberate behaviour change. The frontend loses the screens that have no backend: contract review, drafts, citation graph, precedents, audit log, billing, team, settings and the fake login. They stay in git history.

**Tech Stack:** Python 3.12, uv, FastAPI, psycopg 3, Postgres 17 (pgvector, pg_textsearch), unittest, ruff. Next.js 14, React 18, TanStack Query, Tailwind v4, openapi-typescript. pnpm and Turborepo. GitHub Actions.

**Branch:** `chore/structure-cleanup` (already created from `main` at `aec1d81`).

---

## 0. Ground rules for every task

1. **Behaviour gates.** These must pass after every task unless the task says otherwise:
   - `pnpm test` (backend unit tests). The baseline is 99 run, 6 skipped and 0 failures, once the test script fix in Task 1.2 is in.
   - `pnpm --filter @lexintel/web check-types` and `pnpm lint`.
   - From Task 3.1 on: `uv run python -m unittest tests.test_routes`. This is the route snapshot, created in Task 0.2.
2. **Pure moves are separate from edits.** When a file moves, commit the move together with the import rewrites, and change no logic in that commit. That way `git log --follow` and review stay easy.
3. **No `lexintel_ingest` string left behind.** After Phase 3, `rg -n lexintel_ingest` across the repo must return nothing.
4. **Commit style:** conventional commits (`refactor(api): …`, `chore(repo): …`). Author Smeet Agrawal. No AI attribution lines.
5. **Integration tests** (`LEXINTEL_INTEGRATION_TESTS=1`) need the Compose Postgres. Run them at the end of each phase, not after every task:
   ```bash
   docker compose up -d db
   cd apps/api && LEXINTEL_INTEGRATION_TESTS=1 PYTHONPATH=src uv run --locked --group storage python -m unittest discover -s tests
   ```

---

## Phase 0: Baselines

### Task 0.1: Record the baseline numbers

**Files:**
- Create: `docs/plans/2026-12-01-baseline.md`

**Step 1:** Run each command below and paste its output into the baseline file.
```bash
cd apps/api
PYTHONPATH=src uv run --locked --group storage python -m unittest discover -s tests 2>&1 | tail -3
PYTHONPATH=src uv run --locked python benchmarks/metadata_eval.py --split all 2>&1 | tail -40
cd ../web && pnpm -s check-types && pnpm -s lint
```
Expected:
- Tests: `Ran 99 tests … OK (skipped=6)`.
- Metadata eval: rules-only figures matching `docs/metadata-eval.md`. That means held-out type accuracy 25/26, precision 86%, recall 40%; development 100%/100%; Gujarat family 44/49.
  - If Gujarat is skipped because `LEXINTEL_GUJARAT_CORPUS` isn't set, set it to `~/Desktop/myGithub/gujarat-legal-corpus` and re-run.

**Step 2:** Commit.
```bash
git add docs/plans && git commit -m "docs: record structure-cleanup plan and baselines"
```

### Task 0.2: Snapshot the API routes

This test turns any accidental route change into a failing test.

**Files:**
- Create: `apps/api/tests/test_routes.py`
- Create: `apps/api/tests/routes.txt`

**Step 1:** Write the test.
```python
"""Fail when an HTTP route is added, removed or renamed without updating routes.txt."""

from pathlib import Path
import unittest

from fastapi.routing import APIRoute

from lexintel_ingest.api import app  # rewritten to lexintel.http.app in Phase 3

SNAPSHOT = Path(__file__).with_name("routes.txt")


def current_routes() -> list[str]:
    routes = {
        f"{method} {route.path}"
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    return sorted(routes)


class RouteSnapshotTest(unittest.TestCase):
    def test_routes_match_snapshot(self):
        self.assertEqual(SNAPSHOT.read_text().splitlines(), current_routes())


if __name__ == "__main__":
    SNAPSHOT.write_text("\n".join(current_routes()) + "\n")
```

**Step 2:** Generate the snapshot, then run the test.
```bash
cd apps/api
PYTHONPATH=src uv run --locked python -m tests.test_routes
PYTHONPATH=src uv run --locked python -m unittest tests.test_routes -v
```
Expected: `routes.txt` has 30 lines (22 from `api.py` plus 8 from `chat.py`), and the test passes.

**Step 3:** Commit: `test(api): snapshot HTTP routes`.

---

## Phase 1: Repository hygiene

### Task 1.1: Remove the leftover root folders

`backend/` (1.4 GB: a `.venv` plus caches) and `frontend/` (174 MB: `.next` plus `tsbuildinfo`) are untracked leftovers from before the monorepo. They contain no source files.

**Step 1:** Confirm there is no source code in either one.
```bash
find backend frontend -type f -not -path '*/.venv/*' -not -path '*/.next/*' -not -name '*.pyc' -not -name '*.tsbuildinfo'
```
Expected: no output. If anything is listed, stop and show it to the user.

**Step 2:** Delete them.
```bash
rm -rf backend frontend
```

No commit is needed, because they were untracked.

### Task 1.2: Make `pnpm test` work in a fresh environment

**Problem:** `tests/test_sci_scraper.py:9` imports `botocore`, which only the `storage` dependency group installs. Tests pass locally only because an earlier scrape left boto3 in the venv.

**Files:**
- Modify: `apps/api/package.json` (the `test` script)

**Step 1:** Prove the failure in a clean environment.
```bash
cd apps/api && uv sync --locked && PYTHONPATH=src uv run --locked python -m unittest tests.test_sci_scraper 2>&1 | tail -2
```
Expected: `ModuleNotFoundError: No module named 'botocore'`. Note that `uv sync` without groups removes boto3.

**Step 2:** Change the script to:
```json
"test": "PYTHONPATH=src uv run --locked --group storage python -m unittest discover -s tests -v"
```

**Step 3:** Run `pnpm test`. Expected: `Ran 100 tests … OK (skipped=6)`. That's 99 plus the route snapshot.

**Step 4:** Commit: `fix(api): install the storage group for the test suite`.

### Task 1.3: Delete the unused, broken web Dockerfile

`apps/web/Dockerfile` isn't used by Compose, and it is broken: it looks for the lockfile in `apps/web`, but the lockfile is at the repo root. It also runs `pnpm dev` on Node 18.

**Step 1:**
```bash
git rm apps/web/Dockerfile apps/web/.dockerignore
```

**Step 2:** Commit: `chore(web): remove unused Dockerfile`.

### Task 1.4: Remove dead Python code

These items have no references anywhere in src, tests, benchmarks or scripts. The backend inventory verified this with pyflakes and grep.

**Files:**
- `apps/api/src/lexintel_ingest/metadata/registry.py:26`: delete `Status`.
- `apps/api/src/lexintel_ingest/metadata/extractor.py:318`: delete `schema_subtypes`.
- `apps/api/src/lexintel_ingest/storage.py:182,193`: delete `R2Storage.existing_keys` and `R2Storage.upload_many`.
  - Before deleting, run `rg -n "existing_keys|upload_many" apps README.md`.
  - If the scraper's `--sync` uses either one, keep it. The inventory says it does not.
- `apps/api/src/lexintel_ingest/sci_scraper.py:38`: drop the unused `R2Config` import.
- `apps/api/src/lexintel_ingest/structure.py:10`: drop the unused `Page` import.
- `apps/api/src/lexintel_ingest/metadata/service.py:62`: drop the unused lazy `parse_date` import inside `_typed`.
- `apps/api/src/lexintel_ingest/metadata/classifier.py:246`: drop the unused `runner_up` assignment.
- `apps/api/src/lexintel_ingest/metadata/rules.py:101`: replace the unused walrus variable `value` with a plain expression.
- `apps/api/benchmarks/metadata_eval.py:23`: drop the unused `resolve_fields` import.

**Step 1:** Make the edits.

**Step 2:** Run `pnpm test` and expect it to pass. Then run `uvx pyflakes apps/api/src apps/api/benchmarks` and expect no `imported but unused` or `assigned to but never used` lines.

**Step 3:** Commit: `refactor(api): remove dead code`.

### Task 1.5: Fix stale docs and complete the env examples

**Files:**
- Modify: `README.md`
- Modify: `docs/metadata-extraction-plan.md:121,171`
- Modify: `apps/api/.env.example`

**Step 1:** Fix `README.md`.
- Replace `npm run test` and `npm run cli` (lines 133, 148) with `pnpm test` and `pnpm cli`.
- Line 48: say that Compose also starts the `ranking` service.
- Add a `pnpm dev:answer` row to the command table.

**Step 2:** In `docs/metadata-extraction-plan.md`, replace `/extract` with `/structured`. That's the real answer-service route, defined at `answer_service.py:90`.

**Step 3:** Rewrite `apps/api/.env.example` so it lists every variable the code reads.
- Group the variables by service and write a one-line comment for each.
- The list is in the tooling inventory: `DATABASE_URL`, `LEXINTEL_STORAGE`, `LEXINTEL_OCR_LANGUAGES`, `LEXINTEL_ANSWER_URL`, `LEXINTEL_ANSWER_TIMEOUT`, `LEXINTEL_RANKER_URL`, `LEXINTEL_METADATA_MODEL`, `LEXINTEL_METADATA_TIMEOUT`, `LEXINTEL_PAID_INDEXING`, `OPENROUTER_API_KEY`, `OPENROUTER_API_KEY_FILE`, the six `LEXINTEL_CODEX_*` variables, all seven `R2_*` variables, `LEXINTEL_INTEGRATION_TESTS` and `LEXINTEL_GUJARAT_CORPUS`.
- Leave values empty, or use the defaults from `config.py`.

**Step 4:** Commit: `docs: fix stale commands and routes, document every env var`.

---

## Phase 2: Tooling that keeps it clean

### Task 2.1: Add ruff for Python linting and formatting

**Files:**
- Modify: `apps/api/pyproject.toml`
- Modify: `apps/api/package.json`

**Step 1:** Add to `pyproject.toml`:
```toml
[tool.ruff]
line-length = 110
target-version = "py312"
src = ["src", "tests", "benchmarks"]

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM"]
ignore = ["E501"]  # the formatter owns line length
```
Then run `uv add --group dev ruff`.

**Step 2:** Add these scripts to `apps/api/package.json`:
```json
"lint": "uv run --locked ruff check src tests benchmarks && uv run --locked ruff format --check src tests benchmarks",
"format": "uv run --locked ruff check --fix src tests benchmarks && uv run --locked ruff format src tests benchmarks"
```

**Step 3:** Run `pnpm --filter @lexintel/api format`. Then run `pnpm test`, which must still pass.
- Read every remaining `ruff check` error and fix it by hand. Don't add blanket ignores.

**Step 4:** Commit in two parts so the formatting noise stays separate:
1. `chore(api): add ruff configuration` (only `pyproject.toml`, `package.json` and `uv.lock`).
2. `style(api): apply ruff format and lint fixes` (everything else).

Then add the second commit's hash to a new `.git-blame-ignore-revs` file and commit that too.

### Task 2.2: Add Prettier for the web app

**Files:**
- Create: `apps/web/.prettierrc.json`: `{ "semi": false, "printWidth": 110 }`. This matches the existing style; check `src/app/billing/page.tsx`, which has no semicolons.
- Modify: `apps/web/package.json` scripts: `"format": "prettier --write src"`, `"format:check": "prettier --check src"`. Run `pnpm --filter @lexintel/web add -D prettier`.

**Step 1:** Run `pnpm --filter @lexintel/web format`, then `check-types` and `lint`, which must pass.

**Step 2:** Commit config and formatting separately, as in Task 2.1. Add the formatting commit to `.git-blame-ignore-revs`.

### Task 2.3: Fix the turbo task graph

`turbo.json:17` makes `check-types` depend on `build`, so every type check runs a full `next build`.

**Files:**
- Modify: `turbo.json`

**Step 1:**
- Change `check-types` to `"dependsOn": ["^check-types"]`.
- Add a `format:check` task with `"outputs": []`.
- Make sure `lint` covers both apps, now that the API has a lint script.
- Add a root `format:check` script.

**Step 2:** Run `pnpm check-types` and expect it to finish in seconds, with no `next build` in the output. Run `pnpm lint` and expect both apps to run.

**Step 3:** Commit: `chore(repo): type-check without building, lint both apps`.

### Task 2.4: Add a CI workflow

**Files:**
- Create: `.github/workflows/ci.yml`

```yaml
name: ci
on:
  pull_request:
  push:
    branches: [main]

jobs:
  api:
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: apps/api
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
        with:
          version: "0.9.17"
      - run: uv run --locked ruff check src tests benchmarks
      - run: uv run --locked ruff format --check src tests benchmarks
      - run: uv run --locked --group storage python -m unittest discover -s tests -v

  web:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: pnpm/action-setup@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 22
          cache: pnpm
      - run: pnpm install --frozen-lockfile
      - run: pnpm --filter @lexintel/web lint
      - run: pnpm --filter @lexintel/web check-types
      - run: pnpm --filter @lexintel/web format:check
```

The API job's test step has no `PYTHONPATH=src`. It relies on Phase 3, which makes the package installable. Until Phase 3 lands, add `env: { PYTHONPATH: src }` to that step, and remove it in Task 3.1.

**Step 1:** Commit: `ci: lint, format-check, type-check and test both apps`. The workflow will run when the PR opens.

---

## Phase 3: Backend package. Rename, make installable, and lay out by feature

### Target layout

Every move below is listed with its source and destination.

```
apps/api/src/lexintel/
  __init__.py
  config.py                    ← config.py (Phase 5 rewrites it)
  db/
    __init__.py                ← db.py  (connection())
    migrate.py                 (new, Phase 6)
    migrations/0001_baseline.sql (new, Phase 6)
  http/
    __init__.py
    app.py                     ← api.py: create_app(), CORS, router includes, /health
    export_openapi.py          (new, Phase 7)
  matters/
    routes.py                  ← api.py matter routes (create/list/get/status/cancel/delete/progress)
    queries.py                 ← matter SQL from api.py
    schemas.py                 (new, Phase 4: Pydantic response models)
  documents/
    routes.py                  ← api.py document routes (list/upload/get/artifact/download/preview/chunks/retry/delete)
    uploads.py                 ← api.py _validate_format, _stage_file, _save_files, _record_upload, Upload
    queries.py                 ← DOCUMENT_SELECT, _documents, _document, chunk, retry and delete SQL
    status.py                  ← ACTIVE, STATUSES, _ui_status, _matter_response, _document_response, _progress_snapshot
    schemas.py                 (new, Phase 4)
  chat/
    routes.py                  ← chat.py routes
    queries.py                 ← chat.py SQL (conversations, matter_queries)
    service.py                 ← chat.ask orchestration (retrieve → generate → store)
    grounding.py               ← answer.py (prompt, parse, verify, render; pure)
    generation.py              ← chat._generate (answer-service HTTP client)
    schemas.py                 (new, Phase 4)
  search/
    retrieval.py               ← retrieval.py
  ingestion/
    worker.py                  ← worker.py (job loop, lease, heartbeat)
    jobs.py                    ← the ingestion_jobs SQL from worker.py (claim/lease/fail/transition)
    indexing.py                ← worker._index, _cached_vectors, _save_vectors, _await_key
    embeddings.py              ← embeddings.py
  parsing/
    pipeline.py                ← pipeline.py (parse_document, assemble, rebuild; subprocess entry)
    native_pdf.py              ← native_pdf.py
    pdf_pages.py               ← pdf_pages.py
    layout.py                  ← layout.py
    structure.py               ← structure.py (sections, chunks, references only after Phase 5)
    text.py                    (new: shared _lines/_span/_field helpers, made public)
    inspect.py                 ← __main__.py (the PDF inspector CLI)
  metadata/                    ← metadata/ (unchanged files) plus:
    routes.py                  ← api.py /schemas and /metadata routes
    queries.py                 ← api._parsed, _store, _mark_running, and the requeue SQL shared with backfill
  ranking/
    service.py                 ← rank_service.py
    embeddings.py              ← local_embeddings.py
    reranker.py                ← local_reranker.py
  codex/
    service.py                 ← answer_service.py
  scraper/
    sci.py                     ← sci_scraper.py
    r2.py                      ← storage.py
```

Rules for the layout:
- `routes.py` files do HTTP only: parse the request, call a service or queries module, return the result.
- `queries.py` files are the only place SQL lives, apart from `ingestion/jobs.py`, `ranking/service.py` and `metadata/backfill.py` (which calls `metadata/queries`).
- Nothing outside `http/` and `*/routes.py` imports FastAPI, except the two sidecar services, `ranking/service.py` and `codex/service.py`, which are separate apps.

### Task 3.1: Rename the package to `lexintel` and make it installable

The package's name says "ingest", but it holds the whole backend. Being installable removes every `PYTHONPATH=src`.

**Files:**
- `git mv apps/api/src/lexintel_ingest apps/api/src/lexintel`
- Modify: `apps/api/pyproject.toml`
- Modify: `apps/api/Dockerfile`
- Modify: `apps/api/package.json`, the root `package.json`, `compose.yaml`, `README.md`, `docs/*.md`, `apps/api/benchmarks/*.md`, every test and benchmark

**Step 1:** Rename the package and rewrite every reference.
```bash
git mv apps/api/src/lexintel_ingest apps/api/src/lexintel
rg -l lexintel_ingest --hidden -g '!.git' -g '!node_modules' -g '!*.lock' | xargs sed -i '' 's/lexintel_ingest/lexintel/g'
rg -n lexintel_ingest --hidden -g '!.git' -g '!node_modules'   # expect: nothing
```
This covers the `mock.patch` strings in the tests and the `-m lexintel_ingest.pipeline` subprocess in `worker.py:136`.

**Step 2:** Update `pyproject.toml`.
- Rename the project: `name = "lexintel-api"`.
- Delete `[tool.uv] package = false`, but keep the rest of `[tool.uv]`.
- Add:
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/lexintel"]

[project.scripts]
lexintel-inspect = "lexintel.parsing.inspect:main"
```
- Run `uv lock`.

**Step 3:** Remove `PYTHONPATH=src` from every script in `apps/api/package.json`, and from the CI workflow if Task 2.4 added it. In the `Dockerfile`, delete `ENV PYTHONPATH=/app/src`. Change both `uv sync` lines to a two-step install, so the dependency layer stays cached:
```dockerfile
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project            # add --group parser in the worker stage
COPY src ./src
RUN uv sync --locked --no-dev                                 # add --group parser in the worker stage
```

**Step 4:** Run `pnpm test` and `pnpm --filter @lexintel/api lint`. Then rebuild the images:
```bash
docker compose build api worker ranking && docker compose up -d && curl -fsS localhost:8000/health
```
Expected: tests pass and `/health` returns OK.

**Step 5:** Commit: `refactor(api): rename package to lexintel and make it installable`.

### Task 3.2: Move the leaf modules into their feature folders

These files move without being split. One commit per package, with no logic edits.

For each group below:
1. Create the folder with an empty `__init__.py`.
2. `git mv` the files.
3. Rewrite the imports with `rg`/`sed`. Remember that relative imports change depth: `from .config` becomes `from ..config`.
4. Fix any `mock.patch` strings that name the old path.
5. Run `pnpm test`, then commit.

| Commit | Moves |
|---|---|
| `refactor(api): move parsing modules into lexintel.parsing` | `pipeline.py`, `native_pdf.py`, `pdf_pages.py`, `layout.py`, `structure.py` → `parsing/`; `__main__.py` → `parsing/inspect.py`. Update `worker.py`'s subprocess to `-m lexintel.parsing.pipeline`, `tests/test_native_pdf.py:55` to `-m lexintel.parsing.inspect`, and the `cli` script to `uv run --locked lexintel-inspect`. |
| `refactor(api): move retrieval into lexintel.search` | `retrieval.py` → `search/retrieval.py`. Patch strings: `lexintel.search.retrieval.settings` and `lexintel.search.retrieval._ranked_references`. |
| `refactor(api): move local ranking service into lexintel.ranking` | `rank_service.py` → `ranking/service.py`; `local_embeddings.py` → `ranking/embeddings.py`; `local_reranker.py` → `ranking/reranker.py`. Update compose.yaml's ranking `command` to `lexintel.ranking.service:app`. |
| `refactor(api): move the Codex answer service into lexintel.codex` | `answer_service.py` → `codex/service.py`. Update the `answer` script to `uvicorn lexintel.codex.service:app`. |
| `refactor(api): move the scraper and R2 storage into lexintel.scraper` | `sci_scraper.py` → `scraper/sci.py`; `storage.py` → `scraper/r2.py`. Update the `scrape` script to `-m lexintel.scraper.sci`, the README, and the patch strings `lexintel.scraper.r2.boto3.client`, `lexintel.scraper.sci.JudgmentScraper` and `lexintel.scraper.sci.time.sleep`. |
| `refactor(api): move the worker into lexintel.ingestion` | `worker.py` → `ingestion/worker.py`; `embeddings.py` → `ingestion/embeddings.py`. Update the `worker` script, the Dockerfile `CMD`, and the patch strings `lexintel.ingestion.worker.embedding_key`, `.MAX_BATCH_ITEMS` and `.metadata_model`. |
| `refactor(api): move db connection into lexintel.db` | `db.py` → `db/__init__.py`. Imports stay `from ..db import connection`. |

**Check after each commit:**
```bash
rg -n "^from \.\w+ import|^from \.\. import" apps/api/src/lexintel | head   # sanity-check relative depth
pnpm test
```

### Task 3.3: Split `api.py` and `chat.py` into feature routers

**Files:**
- Create the `http/app.py`, `matters/`, `documents/`, `metadata/routes.py`, `metadata/queries.py` and `chat/` modules listed in the target layout.
- Delete: `api.py`, `chat.py`, `answer.py` (which becomes `chat/grounding.py`).

**Step 1:** `git mv src/lexintel/answer.py src/lexintel/chat/grounding.py`, rewrite the imports, run the tests, and commit: `refactor(api): move answer grounding into lexintel.chat`.

**Step 2:** Create `http/app.py`:
```python
"""Build the LexIntel HTTP application."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..chat.routes import router as chat_router
from ..db import connection
from ..documents.routes import router as documents_router
from ..matters.routes import router as matters_router
from ..metadata.routes import router as metadata_router


def create_app() -> FastAPI:
    app = FastAPI(title="LexIntel")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )
    for router in (matters_router, documents_router, metadata_router, chat_router):
        app.include_router(router)

    @app.get("/health")
    def health():
        ...  # body moved verbatim from api.py:246-250

    return app


app = create_app()
```

**Step 3:** Move each handler verbatim into its feature's `routes.py`, which uses `APIRouter()`.
- Route paths must stay exactly the same. `tests/test_routes.py` enforces this.
- Move helpers as follows:
  - `_validate_format`, `_stage_file`, `_save_files`, `_record_upload` and `Upload` go to `documents/uploads.py`.
  - `ACTIVE`, `STATUSES`, `_ui_status`, `_matter_response`, `_document_response` and `_progress_snapshot` go to `documents/status.py`.
  - Matter and document SQL go to the `queries.py` modules.
- Name the query functions after what they do, for example `queries.get_matter(conn, matter_id)`, `queries.list_documents(conn, matter_id, filters)`, `queries.requeue_for_index(conn, document_id)`.
- Merge the two copies:
  - `api._require_matter` and `chat._matter` become one function, `matters.queries.require_matter`.
  - The requeue SQL that appears in both `api._store` (`api.py:356-364`) and `backfill.main` (`backfill.py:86-92`) becomes `metadata.queries.requeue_for_index(conn, document_id, *, only_if_ready: bool)`. The flag keeps backfill's extra status guard.
  - `worker.metadata_model()` (`worker.py:173`) and `backfill.main:53` both build `AnswerServiceModel(settings.answer_url, timeout=settings.metadata_timeout)`. Use `metadata.extractor.default_model()` for both.
- `api.py:393` lazily imports `metadata_model` from the worker. Replace that with a top-level import of `metadata.extractor.default_model`.
  - Update the patch target in `tests/test_metadata_integration.py:72,139` to `lexintel.metadata.routes.default_model`.

**Step 4:** Split `chat.ask` (`chat.py:77-123`):
- `chat/routes.py` keeps the HTTP shape.
- `chat/service.py: ask(matter_id, question, conversation_id) -> dict` holds the three-step flow: retrieve inside a short transaction, generate with no transaction open, then store.
- `chat/generation.py` holds `_generate`, renamed to `generate`.
- Update `tests/test_answer.py:107-134`. Its `patch.object(chat, …)` calls now patch `lexintel.chat.service` (connection, search_passages, serialize_source, settings) and `lexintel.chat.generation.httpx.Client.post`.

**Step 5:** Update `tests/test_routes.py`, `tests/test_integration.py` and `tests/test_metadata_integration.py` to import `from lexintel.http.app import app`. Update the uvicorn targets in the `dev` script and the Dockerfile to `lexintel.http.app:app`.

**Step 6:** Check:
```bash
pnpm test                                   # includes the route snapshot
rg -n "execute\(" apps/api/src/lexintel --glob '*routes.py'   # expect: nothing. SQL lives only in queries/jobs modules
wc -l apps/api/src/lexintel/*/routes.py    # each should be well under 250 lines
```
Then run the integration tests (Ground rule 5).

**Step 7:** Commit in four parts: `refactor(api): split matter routes`, `… document routes`, `… metadata routes`, `… chat routes and service`. Run the tests between each one.

### Task 3.4: Separate the worker's job SQL from its control loop

**Files:**
- Create: `ingestion/jobs.py` and `ingestion/indexing.py`
- Modify: `ingestion/worker.py`

**Step 1:** Move these into `jobs.py`, keeping SQL and behaviour identical: `claim_job`, `_lease_parameters`, `_require_lease`, `_heartbeat` (SQL only), `_fail`, and the status transitions at `worker.py:209,224,305`, named `mark_indexing`, `mark_awaiting_index` and `mark_ready`.

**Step 2:** Move `_await_key`, `_cached_vectors`, `_save_vectors` and `_index` into `indexing.py`. Rename `_index` to `index_chunks`, because `tests/test_ingestion.py` imports it; update that import.

**Step 3:** After this, `worker.py` holds only `run_once`, `main`, `_run_parser`, `_get_artifact`, `_save_artifact` and `_enrich`. Run `pnpm test` and the integration tests.

**Step 4:** Commit: `refactor(api): separate ingestion job SQL and indexing from the worker loop`.

### Task 3.5: Stop importing private names across modules

The backend inventory lists every private name that's imported from another module. Make each one public, or move it to where it belongs:

| Private name | Fix |
|---|---|
| `structure._field`, `_lines`, `_span`, used by `metadata/rules`, `extractor` and `service` | Move them to `parsing/text.py` as `field`, `lines` and `span`. Phase 5 also folds `classifier._lines`/`_span` into this module. |
| `rules._india`, used by `extractor` | Rename to `is_indian`. |
| `pipeline._text_page`, used by `benchmarks/metadata_eval.py:25` | Rename to `text_page`. |
| `extractor._passages`, used by `tests/test_metadata.py:336` | Rename to `select_passages`. |
| `chat._restore_query`, used by `tests/test_answer.py:141` | It's now `chat.queries.restore_query`. |
| `rank_service._index_batch`, used by `tests/test_integration.py` | Rename to `index_batch`. |
| `retrieval._ranked_references`, a patch target | Rename to `ranked_references`, and update the patch string. |
| `sci_scraper._parse_date`, used by `tests/test_sci_scraper.py` | Rename to `parse_date`. |

**Step 1:** Make the edits.

**Step 2:** Check that no private names cross modules any more:
```bash
rg -n "import .*\b_[a-z]" apps/api/src apps/api/tests apps/api/benchmarks   # expect: nothing
```

**Step 3:** Run `pnpm test`, then commit: `refactor(api): stop importing private names across modules`.

### Task 3.6: Break the import cycles

There are two cycles. Both are currently hidden by lazy imports:
- `metadata/service` imports `pipeline` inside functions (`service.py:24,106`), and `pipeline` imports `metadata.rules` at the top.
- `structure` imports `metadata.classifier`, and `metadata.*` imports `structure`. Task 3.5 removed the private-helper part of this cycle by moving the helpers to `parsing/text.py`.

**Step 1:** Make the dependency direction one-way: `parsing → metadata`, never the reverse. Do this by passing the rebuild function into `metadata.service`, instead of importing it:
```python
# metadata/service.py
from collections.abc import Callable
Rebuild = Callable[..., dict]   # parsing.pipeline.rebuild

def enrich(artifact, model, *, rebuild: Rebuild, ...): ...
def apply_corrections(artifact, corrections, *, rebuild: Rebuild): ...
```
Callers pass `rebuild=pipeline.rebuild`. Those callers are the worker, `metadata/routes` and backfill.

**Step 2:** Check that no lazy imports are left in src:
```bash
rg -n "^\s+from \.\.?\w* import|^\s+import lexintel" apps/api/src/lexintel   # expect: only third-party lazy imports (docling, torch, transformers, lxml, boto3)
```

**Step 3:** Run `pnpm test`, then commit: `refactor(api): make parsing depend on metadata, not the reverse`.

---

## Phase 4: Typed API contract

### Task 4.1: Add Pydantic response models for every route

Today most routes return bare dicts. The OpenAPI schema therefore says nothing about responses, and the frontend's hand-written types have drifted from reality. The frontend inventory found these mismatches:
- `blob_storage_path` doesn't exist.
- `documents_count`, `queries_count`, `answer_status`, `page_count` and `subtype_fields` are missing from the frontend types.
- `AskResponse` declares 8 fields the backend never sends.

**Files:**
- Create: `matters/schemas.py`, `documents/schemas.py`, `metadata/schemas.py`, `chat/schemas.py`
- Modify: every `routes.py` (add `response_model=`)
- Create: `apps/api/tests/test_contract.py`

**Step 1:** Write a contract test first. It runs against the integration database, uploads `test_cases/matter1_ip_dispute/complaint_patent_infringement.txt` once, calls every GET route and `POST /ask`, and validates each JSON response against its route's `response_model`. It's gated by `LEXINTEL_INTEGRATION_TESTS=1`, like the other integration tests.
```python
for route in app.routes:
    if isinstance(route, APIRoute) and route.response_model is not None:
        ...  # call it with real IDs and run route.response_model.model_validate(response.json())
```
Also add this unit test: every `APIRoute` except the SSE route `/matters/{matter_id}/progress` and the two file routes (`/download`, `/preview`) has a `response_model`. Run it and expect it to fail.

**Step 2:** Write the models from what the code actually returns. Don't use the frontend types as the source. Read the source lines:
- `_matter_response` (`api.py:176`)
- `_document_response` and `DOCUMENT_SELECT` (`api.py:42-58`, `188`)
- `metadata_view` (`metadata/service.py:145`)
- `registry.describe` (`registry.py:266`)
- `serialize_source` (`retrieval.py:122-142`)
- `chat.ask`'s return value (`chat.py:118-123`)
- `chat.list_conversations` and `get_conversation` (`chat.py:126-165`)
- `answer.Result` and `verify` (`answer.py:59-136`)

Fields that can be null must be `X | None`. Keep the JSON field names exactly as they are today. Never-null-but-meaningless fields, `summary: None` and `tokens_used: 0`, are kept in this task; Task 7.2 removes them together with the frontend.

**Step 3:** Run the unit tests and the contract test. Expect both to pass.

**Step 4:** Commit: `feat(api): typed response models for every route`.

### Task 4.2: Export the OpenAPI schema

**Files:**
- Create: `apps/api/src/lexintel/http/export_openapi.py`
```python
"""Write the API's OpenAPI schema as JSON, for the frontend type generator."""

import json
import sys

from .app import app


def main() -> None:
    json.dump(app.openapi(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
```
- Modify: `apps/api/package.json`, adding `"openapi": "uv run --locked python -m lexintel.http.export_openapi > ../web/src/lib/api/openapi.json"`.

**Step 1:** Run `pnpm --filter @lexintel/api openapi`, then commit: `feat(api): export the OpenAPI schema`.

---

## Phase 5: Metadata. One classifier, one set of helpers

### Task 5.1: Fold the legacy classifier and extractor into `metadata/`

Today `pipeline.assemble` (`pipeline.py:156-215`):
- runs `structure.classify`, which is a wrapper around `metadata.classifier.classify_rules` that also does a title/Subject fallback;
- then runs the legacy `structure.extract_metadata`;
- then runs `metadata.rules.extract_rule_fields` over the same fields. That last step overwrites `case_number`, `parties`, `decision_date`, `filing_date`, `agreement_date`, `title` and `sent_date`, and fills `jurisdiction` only when it's missing.

On top of that, `parse_document` runs the rules classifier a second time (`pipeline.py:113`).

**Files:**
- Modify: `parsing/structure.py` (remove `classify`, `extract_metadata`, `_date_value`, `_capture`, `_parties`, `DATE`)
- Modify: `metadata/classifier.py` (add a `classify(pages, blocks)` that includes the title fallback from `structure.py:58-74`)
- Modify: `metadata/rules.py` (absorb the legacy-only behaviour, listed in Step 1)
- Modify: `parsing/pipeline.py`, `tests/test_metadata.py`, `tests/test_structure.py`, `benchmarks/metadata_eval.py`

**Step 1:** List what only the legacy code produces. Diff, field by field, the profile from legacy plus rules against the profile from rules alone, across every document in the eval sets:
```bash
uv run --locked python benchmarks/metadata_eval.py --split all --dump-profiles /tmp/legacy.json
```
Add the `--dump-profiles` flag in this step. Then temporarily skip `extract_metadata` in `assemble`, dump to `/tmp/rules_only.json`, and diff the two files.

From reading the code, the known legacy-only behaviours are:
- `jurisdiction` with `method="recognized_court"` (`structure.py:183`);
- `instrument_number` (`structure.py:199`), which isn't in the registry. Decide whether to add it to the `notification` schema in the registry or drop it. Default: drop it, because no schema declares it and the UI can't show it.
- the Subject/Re title fallback (`structure.py:66`);
- legacy agreement/pleading fields that the rules fill only through `_set`, because rules keep legacy values that are already found.

**Step 2:** Port each legacy-only behaviour that the diff shows makes a difference into `metadata/rules.py` or the new `metadata.classifier.classify`. Port one behaviour per commit, each with a unit test in `tests/test_metadata.py` that was failing before the port.

**Step 3:** Delete the legacy functions, and route `pipeline` through `metadata.classifier.classify` and `metadata.rules.extract_rule_fields` only. Classify once:
- `parse_document` passes its first classification into `assemble`, instead of `assemble` classifying again.

**Step 4: the gate.**
```bash
uv run --locked python benchmarks/metadata_eval.py --split all
```
Expected: type accuracy, precision and recall all **equal to or better than** `docs/plans/2026-12-01-baseline.md` on dev, held-out and Gujarat. Any drop blocks the commit. Go back to Step 2.

**Step 5:** Commit: `refactor(api): one rule classifier and extractor for metadata`.

### Task 5.2: Unify the small duplicate helpers

Each change is a separate commit, with `pnpm test` and the rules-only eval re-run after it.

- **`_lines`/`_span`:**
  - `classifier._lines` and `_span` (`classifier.py:142,153`) duplicate `parsing/text.lines`/`span`.
  - They aren't identical: the classifier version strips text and tracks the leading-whitespace offset. Keep both behaviours as `text.lines(pages, strip=False)`.
- **Date patterns:** `normalize.DATE_PATTERN` and `normalize.parse_date` are now the only ones. Task 5.1 removed `structure.DATE` and `_date_value`.
- **Quote normalization:** `chat/grounding.normalize`/`compact`/`_location` (answers) overlap with `metadata/verify._normalized`/`Locator` (metadata). **Don't merge these in this plan.**
  - They normalize differently, and merging them changes citation matching.
  - Record the overlap in `docs/architecture.md` (Task 8.1) as a known duplicate, with the reason.

### Task 5.3: Explicit configuration instead of import-time env reads

**Problem:** `config.Settings` reads the environment when the module is imported, so tests have to patch `settings` on each module (`api.settings`, `retrieval.settings`, `chat.settings`).

**Files:**
- Modify: `config.py`

**Step 1:** Keep `Settings` frozen, but build it in a function:
```python
@dataclass(frozen=True)
class Settings:
    database_url: str
    storage: Path
    ...
    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        return cls(database_url=env.get("DATABASE_URL", "postgresql://lexintel:lexintel-local@127.0.0.1/lexintel"), ...)

@functools.cache
def get_settings() -> Settings:
    return Settings.from_env()
```

**Step 2:** Replace every `from ..config import settings` with `get_settings()`, called inside functions.

**Step 3:** Change the tests to set `get_settings.cache_clear()` and patch `os.environ`, instead of patching each module's `settings`.
- Move the Codex variables in `codex/service.py:21-26` into this module, under `codex_*` fields.
- Do the same for the R2 variables in `scraper/r2.py`: `R2Config.from_env` stays, but reads through a `Mapping`.

**Step 4:** Run `pnpm test`, then commit: `refactor(api): read configuration on demand instead of at import`.

---

## Phase 6: Database migrations

Today the schema lives in three init scripts that only run when the Postgres volume is empty. Any change to an existing database is a manual `psql -f`, as in the pending metadata rollout.

### Task 6.1: Add a baseline migration and a runner

**Files:**
- Create: `apps/api/src/lexintel/db/migrations/0001_baseline.sql`
- Create: `apps/api/src/lexintel/db/migrate.py`
- Create: `apps/api/tests/test_migrate.py`
- Delete: `apps/api/db/schema.sql`, `retrieval.sql`, `local-ranking.sql`. Keep `apps/api/db/Dockerfile`, which builds the Postgres image.

**Step 1:** Write `0001_baseline.sql`.
- Concatenate `schema.sql`, `retrieval.sql` and `local-ranking.sql`, in that order.
- Make every statement idempotent, so the migration can run against databases that already exist:
  - `CREATE TABLE` becomes `CREATE TABLE IF NOT EXISTS`.
  - `CREATE INDEX` becomes `CREATE INDEX IF NOT EXISTS`.
  - Change the `ALTER TABLE ingestion_jobs ADD COLUMN` lines at `schema.sql:73-75` to `ADD COLUMN IF NOT EXISTS`.
  - The function already uses `CREATE OR REPLACE`.
  - Change the triggers to `CREATE OR REPLACE TRIGGER`; Postgres 14 and later support it.
  - The backfill INSERT already uses `ON CONFLICT DO NOTHING`.

**Step 2:** Write the failing test. It's gated by `LEXINTEL_INTEGRATION_TESTS=1`, runs in a throwaway schema, and uses the same `search_path` trick as `benchmarks/retrieval.py:105`.
```python
class MigrateTest(unittest.TestCase):
    def test_applies_once_and_is_idempotent(self):
        first = migrate(dsn, schema="migrate_test")
        second = migrate(dsn, schema="migrate_test")
        self.assertEqual(first, ["0001_baseline"])
        self.assertEqual(second, [])
```

**Step 3:** Write `migrate.py`.
```python
"""Apply numbered SQL migrations in order, each exactly once."""

from pathlib import Path
import logging

import psycopg

from ..config import get_settings

MIGRATIONS = Path(__file__).with_name("migrations")
LOCK_ID = 7_419_001  # serializes concurrent runs (api, worker and ranking may start together)
logger = logging.getLogger(__name__)


def migrate(dsn: str | None = None, *, schema: str | None = None) -> list[str]:
    applied: list[str] = []
    with psycopg.connect(dsn or get_settings().database_url) as conn:
        if schema:
            conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            conn.execute(f'SET search_path TO "{schema}", public')
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_ID,))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            conn.commit()
            done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
            for path in sorted(MIGRATIONS.glob("*.sql")):
                if path.stem in done:
                    continue
                with conn.transaction():
                    conn.execute(path.read_text())
                    conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
                applied.append(path.stem)
                logger.info("applied %s", path.stem)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))
    return applied


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    applied = migrate()
    print(f"{len(applied)} migration(s) applied" if applied else "database is up to date")


if __name__ == "__main__":
    main()
```
- Add `"migrate": "uv run --locked python -m lexintel.db.migrate"` to `apps/api/package.json`.
- Add `"db:migrate": "pnpm --filter @lexintel/api run migrate"` to the root `package.json`.
- Make sure `pyproject.toml`'s hatch build includes `src/lexintel/db/migrations/*.sql`. Hatch includes non-Python files inside the package by default, so verify with `uv build && unzip -l dist/*.whl | grep baseline`.

**Step 4:** Run the test and expect it to pass. Then run against the existing local database:
```bash
docker compose up -d db && pnpm db:migrate   # expect "1 migration(s) applied", with no errors on the existing tables
pnpm db:migrate                              # expect "database is up to date"
```

**Step 5:** Update `compose.yaml`.
- Remove the three init-script mounts from `db`.
- Change the `db` healthcheck to `pg_isready -h 127.0.0.1 -U lexintel` only. It currently depends on the `ingestion_jobs` table existing.
- Add a one-shot service:
```yaml
  migrate:
    image: lexintel-api:latest
    build:
      context: ./apps/api
      target: api
    command: ["python", "-m", "lexintel.db.migrate"]
    environment:
      DATABASE_URL: postgresql://lexintel:lexintel-local@db/lexintel
    depends_on:
      db:
        condition: service_healthy
```
- Change `api`, `worker` and `ranking` to `depends_on: { migrate: { condition: service_completed_successfully } }`.

**Step 6:** Update `benchmarks/retrieval.py:105-108`. It reads `db/schema.sql` and `db/retrieval.sql` to build a temporary schema; replace that with `migrate(dsn, schema=...)`.

**Step 7:** Test from a fresh volume:
```bash
docker compose down && docker volume create lexintel_migrate_check
docker compose -p lexintel-check up -d --build && docker compose -p lexintel-check logs migrate   # expect "1 migration(s) applied"
curl -fsS localhost:8000/health
docker compose -p lexintel-check down -v
```

**Step 8:** Update the README. Its "re-apply retrieval.sql" instructions (`README.md:158-159`) become `pnpm db:migrate`, and the steps for adding a migration (a new numbered file; never edit an applied file) get documented.

**Step 9:** Commit: `feat(api): versioned SQL migrations replace init scripts`.

---

## Phase 7: Frontend. Show only what exists

### Task 7.1: Remove the screens that have no backend

The frontend inventory marks each item below as DEAD. Delete them; git history keeps them.

| Remove | Where |
|---|---|
| Pages | `src/app/precedents/`, `billing/`, `team/`, `settings/`, `login/` (fake login: it stores `demo-token`, which nothing ever reads) |
| Tabs in `src/app/matters/[id]/page.tsx` | Contract Review (738-939), Draft Assistant (942-1112), Citation Graph (1115-1117), Audit Log (1120-1187), their `TabsTrigger`s (625-644), the hooks at 106-110, and the dead "Export Bundle" button (591-595) |
| Components | `CitationGraph.tsx`, `CitationGraphTab.tsx`, `VerificationBar.tsx`, `ConflictAlert.tsx`, `InlineCitation.tsx`, `ComingSoon.tsx`. In `DocumentViewer.tsx`, the default export, `ChunksView` and `OriginalView`; keep `ChunkCard`, `groupChunksByPage` and `uniqueSections`, and move them in Task 7.3 |
| Dead branches in live components | `ChatPanel.tsx`: confidence badge (41, 295), issue analysis (224-256), the VerificationBar and ConflictAlert usage (258-273), the InlineCitation parsing (217-218). `CitationPanel.tsx`: verification UI (40-41, 59+), case-law branches (74, 96, 123), courtLevel/bindingAuthority/documentStatus/effectiveDate (163-199) |
| Hooks in `use-matters.ts` | `useContractReview`, `useRunContractReview`, `useDrafts`, `useCreateDraft`, `useAuditLog`, `usePrecedentSearch`, `useSavedPrecedents`, `useSavePrecedent`, `useDeletePrecedent`, `useMatterGraph`. Also the invalidations of the dead keys `"audit-log"`, `"contract-review"` and `"drafts"` (lines 213, 227, 287, 316) |
| api-services functions | everything marked DEAD in the inventory, plus `getMatterStatus` (unused), `updateConversationTitle` (no PATCH route) and the graph helpers at 666-738 |
| Types | every type in `types.ts` and `api-services.ts` that the inventory marks DEAD or unused. Task 7.2 replaces the rest |
| Sidebar | the Precedents, Team, Billing and Settings entries (`Sidebar.tsx:21-26`) |
| ui primitives | `card.tsx`, `separator.tsx`, `switch.tsx`, `tooltip.tsx`, `progress.tsx` |
| Dependencies | `@xyflow/react`, `@dagrejs/dagre`, `react-markdown`, `@radix-ui/react-progress`, `@radix-ui/react-separator`, `@radix-ui/react-switch`, `@radix-ui/react-tooltip`, `@radix-ui/react-dropdown-menu`, `@radix-ui/react-label`, `autoprefixer`. `postcss` is pulled in by `@tailwindcss/postcss`; check with `pnpm why postcss` before removing it |

Also fix these:
- `MultiStageProgress.tsx:10-18`: `STAGES` must match what the backend emits: `uploaded`, `chunking`, `embedding`, `ready`. Also handle `error`, which currently produces index -1.
- `matters/page.tsx:141-145`: the row "more" button does nothing. Wire it to a delete confirmation that uses the existing `useDeleteMatter` hook, which is created but never called.
- `dashboard/page.tsx:162-179`: the "Activity" panel is hard-coded empty. Remove it.

**Step 1:** Delete in this order, running `pnpm --filter @lexintel/web check-types` after each one so every break shows up:
1. pages and tabs;
2. components;
3. hooks;
4. api functions;
5. types;
6. dependencies (`pnpm --filter @lexintel/web remove …`).

**Step 2:** Check that no dead routes are referenced any more:
```bash
rg -n "contract-review|drafts|audit-log|precedents|/graph|good-law|demo-token|blob_storage_path" apps/web/src   # expect: nothing
pnpm --filter @lexintel/web check-types && pnpm --filter @lexintel/web lint && pnpm --filter @lexintel/web build
```

**Step 3:** Commit in pieces: `refactor(web): remove screens without a backend`, `refactor(web): remove verification and conflict UI the API never feeds`, `chore(web): drop unused dependencies and primitives`, `fix(web): progress stages match the API; wire matter delete`.

### Task 7.2: Generate API types from the backend

**Files:**
- Create: `apps/web/src/lib/api/openapi.json` (generated in Task 4.2)
- Create: `apps/web/src/lib/api/schema.d.ts` (generated)
- Create: `apps/web/src/lib/api/types.ts` (friendly aliases)
- Modify: `apps/web/package.json`
- Delete: `apps/web/src/lib/types.ts`, and all interfaces in `api-services.ts`

**Step 1:** Install the generator and add the script:
```bash
pnpm --filter @lexintel/web add -D openapi-typescript
```
```json
"gen:api": "openapi-typescript src/lib/api/openapi.json -o src/lib/api/schema.d.ts"
```
Add a root script that runs both halves: `"gen:api": "pnpm --filter @lexintel/api openapi && pnpm --filter @lexintel/web gen:api"`.

**Step 2:** Write `types.ts` with one alias per response model, for example:
```ts
import type { components } from "./schema"

type Schemas = components["schemas"]
export type Matter = Schemas["MatterResponse"]
export type MatterDocument = Schemas["DocumentResponse"]
export type DocumentMetadata = Schemas["DocumentMetadataResponse"]
export type AskResponse = Schemas["AskResponse"]
// … one per model from Task 4.1
```

**Step 3:** Point every import of the old types at `@/lib/api/types`.
- Fix the compile errors that show up. These are the real mismatches the inventory found: `blob_storage_path`, the missing `answer_status`, `documents_count`, `page_count`, `subtype_fields`, and others.
- View models such as `Citation` and `QueryMessage` stay as frontend types, but must be built only from generated types.
- Delete the duplicated `RawVerifiedCitation`→`CitationVerification` mapping at `[id]/page.tsx:188-203, 320-336, 387-402`. It only served the dead verification UI.

**Step 4:** Remove the always-empty fields end to end, now that nothing reads them:
- the backend's `summary: None` (`api.py:191`);
- `tokens_used: 0`;
- the frontend's `doc.summary` display (`DocumentTab.tsx:490`).

Update the backend response models, regenerate the types, and re-snapshot the contract test.

**Step 5:** Add a CI check that the generated files are up to date. In the `web` job, add the uv setup and these steps:
```yaml
      - run: pnpm gen:api && git diff --exit-code apps/web/src/lib/api
```

**Step 6:** Run `check-types`, `lint` and `build`, then commit: `feat(web): API types generated from the backend's OpenAPI schema`.

### Task 7.3: Feature folders and a thin matter page

**Target layout:**
```
apps/web/src/
  app/
    (marketing)/page.tsx            ← app/page.tsx (landing page; split its 9 sections into features/marketing/)
    (app)/layout.tsx                ← wraps AppLayout once instead of in every page
    (app)/dashboard/page.tsx
    (app)/matters/page.tsx
    (app)/matters/[id]/page.tsx     ← thin: header, progress, two tabs
    layout.tsx, globals.css
  features/
    matters/     MattersTable, CreateMatterDialog, MatterHeader, use-matters.ts (matter hooks), api.ts
    documents/   DocumentTab, DocumentDetails, ChunkCard, chunk utils, use-documents.ts, api.ts
    chat/        ChatPanel, ChatHistory, CitationPanel, use-chat.ts, api.ts
    progress/    MultiStageProgress, use-progress.ts
    marketing/   Hero, ProductShowcase, Platform, Features, Security, Faq, Cta, Footer, Navbar
  components/
    ui/          shadcn primitives
    layout/      AppLayout, Sidebar, Topbar
    common/      PageHeader, DataTable, StatsCard, ErrorState
  lib/
    api/         client.ts (axios instance, was lib/api.ts), schema.d.ts, openapi.json, types.ts
    query-client.ts, providers.tsx, utils.ts
```

**Step 1:** Split `api-services.ts` into `features/*/api.ts`, and `use-matters.ts` into `features/*/use-*.ts`, by feature. Move the code without changing it, update the imports, and run `check-types`.
- Commit: `refactor(web): api calls and hooks by feature`.

**Step 2:** Move the components into `features/` and `components/{layout,common}`. Update `components.json` aliases if shadcn needs them.
- Commit: `refactor(web): components by feature`.

**Step 3:** Add the `(marketing)` and `(app)` route groups. `(app)/layout.tsx` renders `AppLayout`, so the pages stop wrapping themselves in it. URLs don't change; route groups don't affect paths.
- Commit: `refactor(web): route groups for marketing and app`.

**Step 4:** Thin out `matters/[id]/page.tsx`, which is about 500 lines after Task 7.1.
- Extract `MatterHeader`.
- Extract the Ask AI tab body into `features/chat/AskTab.tsx`, including the chunk-preview dialog at 693-729.
- Extract the conversation and citation state into `features/chat/use-chat-session.ts`.
- Target: the page is under 150 lines and only composes.
- Commit: `refactor(web): thin matter workspace page`.

**Step 5:** Split the landing page's 9 sections (`app/page.tsx:65-614`) into `features/marketing/*`.
- Commit: `refactor(web): landing page sections as components`.

**Step 6:** Delete `apps/web/tsconfig.tsbuildinfo` from the working tree. It's gitignored, so this is only a check. Then confirm no file in `src` is over 400 lines:
```bash
find apps/web/src -name '*.ts*' -not -path '*/ui/*' -not -name 'schema.d.ts' | xargs wc -l | sort -rn | head
```

---

## Phase 8: Documentation and final verification

### Task 8.1: Rewrite the architecture docs

**Files:**
- Create: `docs/architecture.md`
- Modify: `README.md`
- Modify: `docs/legal-document-intelligence.md:137` (module names)
- Decide on: `docs/architecture.html`. It's untracked and was created 30 Nov 22:49. Read it. If it describes the system before this cleanup, replace it with `architecture.md`. Ask the user before deleting it, because it wasn't produced by this plan.

**Step 1:** Write `docs/architecture.md`:
- the five processes and how they talk (the diagram);
- the backend package map from Phase 3, with one line per package saying what belongs there;
- the layering rules (routes → service → queries; parsing → metadata);
- the data model (tables and what writes each);
- the ingestion job lifecycle (statuses from `schema.sql:24-27`);
- how to add a route (model, regenerate types), a migration, or a metadata type;
- known duplicates and why they're kept (Task 5.2).

**Step 2:** Update the README's layout table and commands to the new paths.

**Step 3:** Commit: `docs: architecture and README for the new structure`.

### Task 8.2: End-to-end check in the browser

**Step 1:** Start everything:
```bash
docker compose down -v && docker compose up -d --build
pnpm dev:answer &        # Codex answer service on :8002
pnpm dev:web &
```

**Step 2:** Drive the app with agent-browser, headless, and look at every screenshot:
1. `/` shows the landing page and the CTA goes to `/dashboard`.
2. `/dashboard` shows stats.
3. `/matters`: create a matter with `test_cases/matter1_ip_dispute/complaint_patent_infringement.txt`, watch the progress move through uploaded → chunking → ready, then delete a second test matter through the newly wired menu.
4. Matter → Documents: open the details panel, check that the metadata fields show evidence, correct one field, and re-run extraction.
5. Matter → Ask AI: ask a question from `test_cases/matter1_ip_dispute/questions_and_answers.json`, and check that the answer has citations and that clicking a citation opens the passage.
6. The sidebar shows only Dashboard and Matters.
7. The browser console shows no 404s. Check with `read_network_requests` or the agent-browser console.

**Step 3:** Run the full gates one last time:
```bash
pnpm lint && pnpm check-types && pnpm test && pnpm format:check
cd apps/api && LEXINTEL_INTEGRATION_TESTS=1 uv run --locked --group storage python -m unittest discover -s tests
uv run --locked python benchmarks/metadata_eval.py --split all   # equal to or better than the baseline
rg -n lexintel_ingest --hidden -g '!.git' -g '!node_modules'      # nothing
```

### Task 8.3: Open the PR

**Step 1:** Push and open the PR as Smeet23, following CLAUDE.md:
```bash
gh auth switch --user Smeet23 && test "$(gh api user --jq .login)" = Smeet23 && git push -u origin chore/structure-cleanup && gh pr create --title "Restructure backend by feature, add migrations, trim frontend to the real API" --body-file /tmp/pr-body.md
```

**Step 2:** The PR body lists, per phase, what moved, what was deleted and the gate results, including the before/after metadata eval table. It has no AI attribution.

**Step 3:** Branch cleanup is **optional, and only with explicit user confirmation**. These are merged and could be deleted:
- local `chore/clean-slate`, `feat/grounded-answers`, `feat/metadata-extraction`, `feat/reranker-ranking`, `fix/ui-honest-states`;
- remote `Imp/ui-lentintel`, `feat/chunking`, `feat/conversations`, `feature/frontend-shadcn`, `fix/ui-honest-states`, `chore/clean-slate`, `feat/metadata-extraction`, `feat/sci-judgment-scraper`.

These three are **not merged; don't touch them**: `feat/integrating-tweak-cn`, `feat/rag-accuracy-concept-extraction`, `review/rag-architecture-findings`.

---

## Out of scope (found during the review, needs a product decision)

1. **Authentication and users.** There's no user model, no login and no access control. CORS rejects `Authorization` headers. This is a feature, not a cleanup.
2. **Unused OpenRouter embeddings.** `document_chunks.embedding` (1024-dim OpenRouter vectors) and the `document_chunks_bm25` index are written by the worker but never read. Retrieval uses `lexical_passages` and `local_passage_vectors`. Either retrieval starts using them, or paid indexing and the table go away.
3. **`benchmarks/evidence_model.py`** imports `mlx_lm`, which isn't in `uv.lock`. Under the "no local models" rule it should probably be deleted.
4. **The teammate's metadata testing** happens on `main`. Coordinate merge timing so the rename (Phase 3) doesn't land in the middle of their test cycle.
