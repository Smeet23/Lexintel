-- Model metadata runs as a second job phase after the artifact is published (and searchable).

ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_status_check;
ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_status_check CHECK (
    status IN ('queued', 'parsing', 'retrying', 'extract_queued', 'extracting', 'ready', 'ready_with_warnings',
               'failed', 'cancelled')
);

DROP INDEX IF EXISTS ingestion_claim;
CREATE INDEX ingestion_claim ON ingestion_jobs (available_at, created_at)
    WHERE status IN ('queued', 'retrying', 'parsing', 'extract_queued', 'extracting');

-- Background extractions the API process lost on a restart: mark them partial instead of running forever.
UPDATE parsed_documents
SET artifact = jsonb_set(artifact, '{profile,extraction,status}', '"partial"')
WHERE artifact #>> '{profile,extraction,status}' = 'running';
