-- Baseline: the schema that apps/api/db/{schema,retrieval,local-ranking}.sql created before migrations.
-- Every statement is idempotent, so databases created from those init scripts apply it as a no-op.

-- Matters, documents, ingestion jobs, parsed artifacts and paid-embedding chunks.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

CREATE TABLE IF NOT EXISTS matters (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    matter_id uuid NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    name text NOT NULL,
    file_type text NOT NULL CHECK (file_type IN ('pdf', 'docx', 'txt')),
    sha256 text NOT NULL,
    original_path text NOT NULL,
    preview_path text,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (matter_id, sha256)
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL UNIQUE REFERENCES documents(id) ON DELETE CASCADE,
    status text NOT NULL DEFAULT 'queued' CHECK (
        status IN ('queued', 'parsing', 'indexing', 'retrying', 'awaiting_index', 'ready', 'ready_with_warnings', 'failed', 'cancelled')
    ),
    attempts integer NOT NULL DEFAULT 0,
    available_at timestamptz NOT NULL DEFAULT now(),
    lease_token uuid,
    lease_until timestamptz,
    error_code text,
    error_detail text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((lease_token IS NULL) = (lease_until IS NULL))
);

CREATE INDEX IF NOT EXISTS ingestion_claim ON ingestion_jobs (available_at, created_at)
    WHERE status IN ('queued', 'retrying', 'parsing', 'indexing');

CREATE TABLE IF NOT EXISTS parsed_documents (
    document_id uuid PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    artifact jsonb NOT NULL,
    parsed_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal integer NOT NULL,
    kind text NOT NULL,
    section_name text,
    content text NOT NULL,
    search_text text NOT NULL,
    source_spans jsonb NOT NULL,
    embedding_model text NOT NULL,
    embedding vector(1024) NOT NULL,
    UNIQUE (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS document_chunks_bm25 ON document_chunks USING bm25 (search_text)
    WITH (text_config = 'simple');

CREATE TABLE IF NOT EXISTS embedding_cache (
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    model text NOT NULL,
    input_sha256 text NOT NULL,
    embedding vector(1024) NOT NULL,
    PRIMARY KEY (document_id, model, input_sha256)
);

ALTER TABLE ingestion_jobs
    ADD COLUMN IF NOT EXISTS embedding_requests integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS embedding_tokens bigint NOT NULL DEFAULT 0;

-- Lexical search passages, kept in sync with parsed artifacts; conversations and questions.
CREATE TABLE IF NOT EXISTS lexical_passages (
    document_id uuid NOT NULL REFERENCES parsed_documents(document_id) ON DELETE CASCADE,
    matter_id uuid NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    ordinal integer NOT NULL,
    search_text text NOT NULL,
    PRIMARY KEY (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS lexical_passages_matter ON lexical_passages (matter_id);
CREATE INDEX IF NOT EXISTS lexical_passages_bm25 ON lexical_passages USING bm25 (search_text)
    WITH (text_config = 'simple');

CREATE OR REPLACE FUNCTION refresh_lexical_passages() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    DELETE FROM lexical_passages WHERE document_id = NEW.document_id;
    INSERT INTO lexical_passages (document_id, matter_id, ordinal, search_text)
    SELECT NEW.document_id, d.matter_id, entry.ordinal - 1, entry.chunk ->> 'search_text'
    FROM documents d
    CROSS JOIN LATERAL jsonb_array_elements(NEW.artifact -> 'chunks') WITH ORDINALITY AS entry(chunk, ordinal)
    WHERE d.id = NEW.document_id;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS parsed_documents_lexical ON parsed_documents;
CREATE TRIGGER parsed_documents_lexical AFTER INSERT ON parsed_documents
    FOR EACH ROW EXECUTE FUNCTION refresh_lexical_passages();
-- Metadata corrections rewrite the artifact without touching its passages; only re-index changed chunks.
DROP TRIGGER IF EXISTS parsed_documents_lexical_update ON parsed_documents;
CREATE TRIGGER parsed_documents_lexical_update AFTER UPDATE OF artifact ON parsed_documents
    FOR EACH ROW WHEN (OLD.artifact -> 'chunks' IS DISTINCT FROM NEW.artifact -> 'chunks')
    EXECUTE FUNCTION refresh_lexical_passages();

INSERT INTO lexical_passages (document_id, matter_id, ordinal, search_text)
SELECT p.document_id, d.matter_id, entry.ordinal - 1, entry.chunk ->> 'search_text'
FROM parsed_documents p JOIN documents d ON d.id = p.document_id
CROSS JOIN LATERAL jsonb_array_elements(p.artifact -> 'chunks') WITH ORDINALITY AS entry(chunk, ordinal)
ON CONFLICT (document_id, ordinal) DO NOTHING;

CREATE TABLE IF NOT EXISTS conversations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    matter_id uuid NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (matter_id, id)
);

CREATE TABLE IF NOT EXISTS matter_queries (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    matter_id uuid NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    conversation_id uuid,
    question text NOT NULL,
    answer text NOT NULL,
    citations jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (matter_id, conversation_id) REFERENCES conversations (matter_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS matter_queries_history ON matter_queries (matter_id, created_at DESC);

-- Local embeddings written by the ranking service.
CREATE TABLE IF NOT EXISTS local_passage_vectors (
    document_id uuid NOT NULL,
    ordinal integer NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (document_id, ordinal),
    FOREIGN KEY (document_id, ordinal) REFERENCES lexical_passages (document_id, ordinal) ON DELETE CASCADE
);
