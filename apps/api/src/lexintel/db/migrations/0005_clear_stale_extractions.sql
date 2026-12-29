-- Extractions whose result was dropped (the model changed the type) or whose worker kept dying left the
-- document "running" after its job had ended. Mark them partial, so they can be extracted again.
UPDATE parsed_documents p
SET artifact = jsonb_set(p.artifact, '{profile,extraction,status}', '"partial"')
FROM ingestion_jobs j
WHERE j.document_id = p.document_id
    AND j.status IN ('ready', 'ready_with_warnings', 'failed', 'cancelled')
    AND p.artifact #>> '{profile,extraction,status}' = 'running';
