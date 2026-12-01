"""Persist matter-scoped evidence search conversations."""

import logging
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Query
from psycopg.types.json import Jsonb
from pydantic import BaseModel, StringConstraints

from lexintel.answer import Result, build_prompt, parse_output, render, verify
from lexintel.config import settings
from lexintel.db import connection
from lexintel.search.retrieval import search_passages, serialize_source

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/matters/{matter_id}")


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    conversation_id: UUID | None = None
    include_legal_research: bool = False


def _matter(conn, matter_id):
    if not conn.execute("SELECT 1 FROM matters WHERE id = %s FOR KEY SHARE", (matter_id,)).fetchone():
        raise HTTPException(404, "Matter not found")


def _conversation(conn, matter_id, conversation_id):
    row = conn.execute(
        "SELECT * FROM conversations WHERE matter_id = %s AND id = %s FOR KEY SHARE",
        (matter_id, conversation_id),
    ).fetchone()
    if not row:
        raise HTTPException(404, "Conversation not found")
    return row


def _new_conversation(conn, matter_id):
    return conn.execute(
        "INSERT INTO conversations (matter_id) VALUES (%s) RETURNING id, created_at",
        (matter_id,),
    ).fetchone()


def _generate(question, sources):
    with httpx.Client(timeout=settings.answer_timeout, trust_env=False) as client:
        response = client.post(
            f"{settings.answer_url.rstrip('/')}/generate",
            json={
                "messages": build_prompt(question, sources),
                "max_tokens": 1024,
            },
        )
        response.raise_for_status()
        data = response.json()
    model = data["model"]
    tokens = data["prompt_tokens"] + data["completion_tokens"]
    if not isinstance(model, str) or type(tokens) is not int or tokens < 0:
        raise ValueError("Invalid generation response")
    try:
        result = verify(parse_output(data["text"]), sources)
    except (ValueError, TypeError):
        result = Result("error")
    return result, model, tokens


def _restore_query(row):
    stored = row["citations"]
    if isinstance(stored, dict):
        return row | {
            "citations": stored["sources"],
            "verified_citations": stored["citations"],
            "answer_status": stored["answer_status"],
        }
    return row


@router.post("/ask")
def ask(matter_id: UUID, request: AskRequest):
    if request.include_legal_research:
        raise HTTPException(400, "Search is available for documents in this matter.")
    # Retrieve in one short transaction, generate with no transaction open, then record the query.
    with connection() as conn:
        _matter(conn, matter_id)
        if request.conversation_id:
            _conversation(conn, matter_id, request.conversation_id)
        ranked, method = search_passages(conn, matter_id, request.question)
        sources = [serialize_source(row, method) for row in ranked]
    answer = (
        f"{len(sources)} matching {'passage' if len(sources) == 1 else 'passages'} from this matter."
        if sources
        else "No matching passages in this matter. Try a case name, clause number, or phrase from the document."
    )
    result = Result("retrieval_only")
    model, local_tokens = method, 0
    if settings.answer_url and sources:
        try:
            result, model, local_tokens = _generate(request.question, sources)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as error:
            logger.warning("Local answer unavailable (%s)", type(error).__name__)
            result = Result("error")
        if result.status in {"answered", "abstained", "unsupported"}:
            answer = render(result)
    stored = (
        sources
        if result.status in {"retrieval_only", "error"}
        else {
            "sources": sources,
            "citations": result.citations,
            "answer_status": result.status,
        }
    )
    with connection() as conn:
        _matter(conn, matter_id)
        if request.conversation_id:
            conversation_id = _conversation(conn, matter_id, request.conversation_id)["id"]
        else:
            conversation_id = _new_conversation(conn, matter_id)["id"]
        query_id = conn.execute(
            """
            INSERT INTO matter_queries (matter_id, conversation_id, question, answer, citations)
            VALUES (%s, %s, %s, %s, %s) RETURNING id
            """,
            (matter_id, conversation_id, request.question, answer, Jsonb(stored)),
        ).fetchone()["id"]
    return {
        "answer": answer,
        "sources": sources,
        "citations": result.citations,
        "matter_id": matter_id,
        "query": request.question,
        "query_id": query_id,
        "conversation_id": conversation_id,
        "model": model,
        "tokens_used": 0,
        "local_tokens": local_tokens,
        "answer_status": result.status,
        "verification": result.verification,
    }


@router.get("/conversations")
def list_conversations(matter_id: UUID):
    with connection() as conn:
        _matter(conn, matter_id)
        return conn.execute(
            """
            SELECT c.id, c.created_at, COALESCE(MAX(q.created_at), c.created_at) AS updated_at,
                   COUNT(q.id) AS message_count,
                   (array_agg(left(q.question, 80) ORDER BY q.created_at, q.id))[1] AS title,
                   (array_agg(left(q.question, 120) ORDER BY q.created_at DESC, q.id DESC))[1] AS last_message_preview
            FROM conversations c LEFT JOIN matter_queries q ON q.conversation_id = c.id
            WHERE c.matter_id = %s
            GROUP BY c.id
            ORDER BY updated_at DESC, c.id
            """,
            (matter_id,),
        ).fetchall()


@router.post("/conversations", status_code=201)
def create_conversation(matter_id: UUID):
    with connection() as conn:
        _matter(conn, matter_id)
        return _new_conversation(conn, matter_id) | {"title": None}


@router.get("/conversations/{conversation_id}")
def get_conversation(matter_id: UUID, conversation_id: UUID):
    with connection() as conn:
        row = _conversation(conn, matter_id, conversation_id)
        queries = conn.execute(
            "SELECT id, question, answer, citations, created_at FROM matter_queries "
            "WHERE matter_id = %s AND conversation_id = %s ORDER BY created_at, id",
            (matter_id, conversation_id),
        ).fetchall()
    return row | {
        "title": queries[0]["question"][:80] if queries else None,
        "updated_at": queries[-1]["created_at"] if queries else row["created_at"],
        "queries": [_restore_query(query) for query in queries],
    }


@router.delete("/conversations/{conversation_id}")
def delete_conversation(matter_id: UUID, conversation_id: UUID):
    with connection() as conn:
        result = conn.execute(
            "DELETE FROM conversations WHERE matter_id = %s AND id = %s", (matter_id, conversation_id)
        )
        if not result.rowcount:
            raise HTTPException(404, "Conversation not found")
    return {"id": conversation_id, "deleted": True}


@router.get("/queries")
def list_queries(matter_id: UUID, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    with connection() as conn:
        _matter(conn, matter_id)
        rows = conn.execute(
            "SELECT id, question, answer, citations, created_at FROM matter_queries "
            "WHERE matter_id = %s ORDER BY created_at DESC, id DESC LIMIT %s",
            (matter_id, limit),
        ).fetchall()
    return [_restore_query(row) for row in rows]


@router.delete("/queries/{query_id}")
def delete_query(matter_id: UUID, query_id: UUID):
    with connection() as conn:
        result = conn.execute("DELETE FROM matter_queries WHERE matter_id = %s AND id = %s", (matter_id, query_id))
        if not result.rowcount:
            raise HTTPException(404, "Query not found")
    return {"id": query_id, "deleted": True}


@router.delete("/queries")
def delete_queries(matter_id: UUID):
    with connection() as conn:
        _matter(conn, matter_id)
        result = conn.execute("DELETE FROM matter_queries WHERE matter_id = %s", (matter_id,))
    return {"matter_id": matter_id, "deleted_count": result.rowcount}
