"""SQL for conversations and the questions asked in them."""

from uuid import UUID

from psycopg.types.json import Jsonb

from lexintel.errors import NotFound


def lock_conversation(conn, matter_id: UUID, conversation_id: UUID) -> dict:
    row = conn.execute(
        "SELECT * FROM conversations WHERE matter_id = %s AND id = %s FOR KEY SHARE",
        (matter_id, conversation_id),
    ).fetchone()
    if not row:
        raise NotFound("Conversation not found")
    return row


def create_conversation(conn, matter_id: UUID) -> dict:
    return conn.execute(
        "INSERT INTO conversations (matter_id) VALUES (%s) RETURNING id, created_at",
        (matter_id,),
    ).fetchone()


def list_conversations(conn, matter_id: UUID) -> list[dict]:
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


def delete_conversation(conn, matter_id: UUID, conversation_id: UUID) -> None:
    result = conn.execute("DELETE FROM conversations WHERE matter_id = %s AND id = %s", (matter_id, conversation_id))
    if not result.rowcount:
        raise NotFound("Conversation not found")


def insert_query(conn, matter_id: UUID, conversation_id: UUID, question: str, answer: str, stored) -> UUID:
    return conn.execute(
        """
        INSERT INTO matter_queries (matter_id, conversation_id, question, answer, citations)
        VALUES (%s, %s, %s, %s, %s) RETURNING id
        """,
        (matter_id, conversation_id, question, answer, Jsonb(stored)),
    ).fetchone()["id"]


def conversation_queries(conn, matter_id: UUID, conversation_id: UUID) -> list[dict]:
    rows = conn.execute(
        "SELECT id, question, answer, citations, created_at FROM matter_queries "
        "WHERE matter_id = %s AND conversation_id = %s ORDER BY created_at, id",
        (matter_id, conversation_id),
    ).fetchall()
    return [restore_query(row) for row in rows]


def recent_queries(conn, matter_id: UUID, limit: int) -> list[dict]:
    rows = conn.execute(
        "SELECT id, question, answer, citations, created_at FROM matter_queries "
        "WHERE matter_id = %s ORDER BY created_at DESC, id DESC LIMIT %s",
        (matter_id, limit),
    ).fetchall()
    return [restore_query(row) for row in rows]


def delete_query(conn, matter_id: UUID, query_id: UUID) -> None:
    result = conn.execute("DELETE FROM matter_queries WHERE matter_id = %s AND id = %s", (matter_id, query_id))
    if not result.rowcount:
        raise NotFound("Query not found")


def delete_queries(conn, matter_id: UUID) -> int:
    return conn.execute("DELETE FROM matter_queries WHERE matter_id = %s", (matter_id,)).rowcount


def restore_query(row: dict) -> dict:
    """Unpack the stored citations: a list of sources for retrieval-only answers, else sources plus
    verified citations and the answer status."""
    stored = row["citations"]
    if isinstance(stored, dict):
        return row | {
            "citations": stored["sources"],
            "verified_citations": stored["citations"],
            "answer_status": stored["answer_status"],
        }
    return row
