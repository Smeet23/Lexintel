-- Remove paid (OpenRouter) indexing. Search reads BM25 passages and local vectors, never these tables.
-- A job now finishes when its parsed artifact is published.

-- Jobs that stopped at or failed in the paid step already have a published artifact: they are done.
UPDATE ingestion_jobs j
SET status = CASE WHEN jsonb_array_length(COALESCE(p.artifact -> 'warnings', '[]'::jsonb)) > 0
                  THEN 'ready_with_warnings' ELSE 'ready' END,
    lease_token = NULL, lease_until = NULL, error_code = NULL, error_detail = NULL, updated_at = now()
FROM parsed_documents p
WHERE p.document_id = j.document_id AND j.status IN ('awaiting_index', 'indexing', 'retrying', 'failed');

-- A job still marked indexing without an artifact cannot exist, but would be stranded: parse it again.
UPDATE ingestion_jobs
SET status = 'queued', attempts = 0, available_at = now(), lease_token = NULL, lease_until = NULL, updated_at = now()
WHERE status IN ('awaiting_index', 'indexing');

ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_status_check;
ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_status_check CHECK (
    status IN ('queued', 'parsing', 'retrying', 'ready', 'ready_with_warnings', 'failed', 'cancelled')
);

DROP INDEX IF EXISTS ingestion_claim;
CREATE INDEX ingestion_claim ON ingestion_jobs (available_at, created_at)
    WHERE status IN ('queued', 'retrying', 'parsing');

ALTER TABLE ingestion_jobs DROP COLUMN IF EXISTS embedding_requests, DROP COLUMN IF EXISTS embedding_tokens;
DROP TABLE IF EXISTS embedding_cache;
DROP TABLE IF EXISTS document_chunks;
