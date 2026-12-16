-- Move the bulky source layer (pages with per-character boxes, layout blocks, tables) out of `artifact`.
-- Postgres loads a JSONB value whole to read any key of it; the document list, search and ranking
-- read only profile, chunks and warnings, and no longer pay for the source layer.

ALTER TABLE parsed_documents ADD COLUMN IF NOT EXISTS source jsonb NOT NULL DEFAULT '{}'::jsonb;

UPDATE parsed_documents
SET source = (
        SELECT jsonb_object_agg(entry.key, entry.value)
        FROM jsonb_each(artifact) AS entry
        WHERE entry.key IN ('pages', 'layout_blocks', 'tables')
    ),
    artifact = artifact - 'pages' - 'layout_blocks' - 'tables'
WHERE artifact ?| ARRAY['pages', 'layout_blocks', 'tables'];
