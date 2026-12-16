"""Answer a question about a matter: retrieve passages, generate a grounded answer, record the exchange."""

import logging
from uuid import UUID

import httpx

from lexintel.chat import generation, queries
from lexintel.chat.grounding import Result, render
from lexintel.config import get_settings
from lexintel.db import connection
from lexintel.matters.queries import lock_matter
from lexintel.search.retrieval import search_passages, serialize_source

logger = logging.getLogger(__name__)


def ask(matter_id: UUID, question: str, conversation_id: UUID | None = None) -> dict:
    # Retrieve in one short transaction, generate with no transaction open, then record the query.
    with connection() as conn:
        lock_matter(conn, matter_id)
        if conversation_id:
            queries.lock_conversation(conn, matter_id, conversation_id)
        ranked, method = search_passages(conn, matter_id, question)
        sources = [serialize_source(row, method) for row in ranked]
    answer = (
        f"{len(sources)} matching {'passage' if len(sources) == 1 else 'passages'} from this matter."
        if sources
        else "No matching passages in this matter. Try a case name, clause number, or phrase from the document."
    )
    result = Result("retrieval_only")
    model, local_tokens = method, 0
    if get_settings().answer_url and sources:
        try:
            result, model, local_tokens = generation.generate(question, sources)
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
        lock_matter(conn, matter_id)
        if conversation_id:
            conversation_id = queries.lock_conversation(conn, matter_id, conversation_id)["id"]
        else:
            conversation_id = queries.create_conversation(conn, matter_id)["id"]
        query_id = queries.insert_query(conn, matter_id, conversation_id, question, answer, stored)
    return {
        "answer": answer,
        "sources": sources,
        "citations": result.citations,
        "matter_id": matter_id,
        "query": question,
        "query_id": query_id,
        "conversation_id": conversation_id,
        "model": model,
        "tokens_used": 0,
        "local_tokens": local_tokens,
        "answer_status": result.status,
        "verification": result.verification,
    }
