"""Embed a parsed document's passages (reusing cached batches) and publish them as searchable chunks."""

import json
from hashlib import sha256

from psycopg.types.json import Jsonb

from lexintel.db import connection
from lexintel.ingestion.embeddings import MAX_BATCH_ITEMS, MAX_INPUT_BYTES, MODEL, Embedder, EmbeddingFailure
from lexintel.ingestion.jobs import Job, LeaseLost, require_lease


def _cached_vectors(job: Job) -> dict[str, str]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT input_sha256, embedding::text AS vector
            FROM embedding_cache WHERE document_id = %s AND model = %s
            """,
            (job.document_id, MODEL),
        ).fetchall()
    return {row["input_sha256"]: row["vector"] for row in rows}


def _save_vectors(job: Job, values: dict[str, str], tokens: int) -> None:
    with connection() as conn:
        require_lease(conn, job)
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO embedding_cache (document_id, model, input_sha256, embedding)
                VALUES (%s, %s, %s, %s::vector)
                ON CONFLICT DO NOTHING
                """,
                [(job.document_id, MODEL, key, vector) for key, vector in values.items()],
            )
        conn.execute(
            """
            UPDATE ingestion_jobs
            SET embedding_requests = embedding_requests + 1, embedding_tokens = embedding_tokens + %s
            WHERE id = %s
            """,
            (tokens, job.id),
        )


def index_chunks(job: Job, artifact: dict, embedder: Embedder, lost) -> None:
    chunks = artifact["chunks"]
    keys = [sha256(chunk["search_text"].encode("utf-8")).hexdigest() for chunk in chunks]
    unique = {key: chunk["search_text"] for key, chunk in zip(keys, chunks, strict=True)}
    if sum(len(text.encode("utf-8")) for text in unique.values()) > MAX_INPUT_BYTES:
        raise EmbeddingFailure("embedding_input_limit", "Document exceeds the embedding input budget")

    cached = _cached_vectors(job)
    remaining = [key for key in unique if key not in cached]
    for start in range(0, len(remaining), MAX_BATCH_ITEMS):
        if lost.is_set():
            raise LeaseLost
        batch = remaining[start : start + MAX_BATCH_ITEMS]
        result = embedder.embed([unique[key] for key in batch])
        values = {
            key: json.dumps(vector, separators=(",", ":")) for key, vector in zip(batch, result.vectors, strict=True)
        }
        _save_vectors(job, values, result.input_tokens)
        cached.update(values)

    records = [
        (
            job.document_id,
            ordinal,
            chunk["kind"],
            chunk["section_name"],
            chunk["content"],
            chunk["search_text"],
            Jsonb(chunk["source_spans"]),
            MODEL,
            cached[key],
        )
        for ordinal, (key, chunk) in enumerate(zip(keys, chunks, strict=True))
    ]
    with connection() as conn:
        require_lease(conn, job)
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO document_chunks
                    (document_id, ordinal, kind, section_name, content, search_text, source_spans, embedding_model, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                """,
                records,
            )
        conn.execute(
            """
            UPDATE ingestion_jobs SET status = %s, lease_token = NULL, lease_until = NULL, updated_at = now()
            WHERE id = %s
            """,
            ("ready_with_warnings" if artifact["warnings"] else "ready", job.id),
        )
        # After publication the search rows own these vectors. Retain the cache
        # only while an unfinished indexing job can need its batches again.
        conn.execute("DELETE FROM embedding_cache WHERE document_id = %s", (job.document_id,))
