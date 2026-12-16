"""HTTP routes for asking questions about a matter and managing its conversations and query history."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from lexintel.chat import queries, service
from lexintel.chat.schemas import (
    AskRequest,
    AskResponse,
    ConversationDetail,
    ConversationSummary,
    CreatedConversation,
    DeletedQueries,
    QueryRecord,
)
from lexintel.db import connection
from lexintel.http.schemas import Deleted
from lexintel.matters.queries import lock_matter

router = APIRouter(prefix="/matters/{matter_id}")


@router.post("/ask", response_model=AskResponse)
def ask(matter_id: UUID, request: AskRequest):
    if request.include_legal_research:
        raise HTTPException(400, "Search is available for documents in this matter.")
    return service.ask(matter_id, request.question, request.conversation_id)


@router.get("/conversations", response_model=list[ConversationSummary])
def list_conversations(matter_id: UUID):
    with connection() as conn:
        lock_matter(conn, matter_id)
        return queries.list_conversations(conn, matter_id)


@router.post("/conversations", status_code=201, response_model=CreatedConversation)
def create_conversation(matter_id: UUID):
    with connection() as conn:
        lock_matter(conn, matter_id)
        return queries.create_conversation(conn, matter_id) | {"title": None}


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(matter_id: UUID, conversation_id: UUID):
    with connection() as conn:
        row = queries.lock_conversation(conn, matter_id, conversation_id)
        history = queries.conversation_queries(conn, matter_id, conversation_id)
    return row | {
        "title": history[0]["question"][:80] if history else None,
        "updated_at": history[-1]["created_at"] if history else row["created_at"],
        "queries": history,
    }


@router.delete("/conversations/{conversation_id}", response_model=Deleted)
def delete_conversation(matter_id: UUID, conversation_id: UUID):
    with connection() as conn:
        queries.delete_conversation(conn, matter_id, conversation_id)
    return {"id": conversation_id, "deleted": True}


@router.get("/queries", response_model=list[QueryRecord])
def list_queries(matter_id: UUID, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    with connection() as conn:
        lock_matter(conn, matter_id)
        return queries.recent_queries(conn, matter_id, limit)


@router.delete("/queries/{query_id}", response_model=Deleted)
def delete_query(matter_id: UUID, query_id: UUID):
    with connection() as conn:
        queries.delete_query(conn, matter_id, query_id)
    return {"id": query_id, "deleted": True}


@router.delete("/queries", response_model=DeletedQueries)
def delete_queries(matter_id: UUID):
    with connection() as conn:
        lock_matter(conn, matter_id)
        deleted = queries.delete_queries(conn, matter_id)
    return {"matter_id": matter_id, "deleted_count": deleted}
