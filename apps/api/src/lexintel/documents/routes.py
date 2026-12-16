"""HTTP routes for a matter's documents: upload, list, inspect, download, passages, retry and delete."""

import re
from typing import Any
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from lexintel.config import get_settings
from lexintel.db import connection
from lexintel.documents import queries
from lexintel.documents.files import incoming, remove_files, save_files
from lexintel.documents.links import link_known_agreements
from lexintel.documents.schemas import ChunkResponse, DocumentResponse
from lexintel.documents.status import document_response
from lexintel.errors import Conflict
from lexintel.http.schemas import Deleted
from lexintel.matters.queries import get_matter

router = APIRouter(prefix="/matters/{matter_id}")

MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
}


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(
    matter_id: UUID,
    type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    party: str | None = None,
):
    for bound in (date_from, date_to):
        if bound and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", bound):
            raise HTTPException(422, "Dates must be YYYY-MM-DD")
    with connection() as conn:
        get_matter(conn, matter_id)
        rows = queries.list_documents(
            conn,
            matter_id,
            types=type.split(",") if type else None,
            date_from=date_from,
            date_to=date_to,
            party=party,
        )
        return [document_response(doc) for doc in rows]


@router.post("/documents", status_code=202, response_model=DocumentResponse)
def upload_document(matter_id: UUID, file: UploadFile = File(...)):
    _, documents = save_files([incoming(file)], matter_id=matter_id)
    return document_response(documents[0])


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document(matter_id: UUID, document_id: UUID):
    with connection() as conn:
        return document_response(queries.get_document(conn, matter_id, document_id))


@router.get("/documents/{document_id}/artifact", response_model=dict[str, Any])
def get_artifact(matter_id: UUID, document_id: UUID):
    with connection() as conn:
        queries.get_document(conn, matter_id, document_id)
        artifact = queries.get_artifact(conn, document_id)
        if artifact is None:
            raise Conflict("Document has not been parsed yet")
        if any(ref["relation"] == "amends_document" for ref in artifact["references"]):
            link_known_agreements(queries.agreement_candidates(conn, matter_id), artifact)
    return artifact


@router.get("/documents/{document_id}/download")
@router.get("/documents/{document_id}/preview")
def download_document(matter_id: UUID, document_id: UUID, request: Request):
    with connection() as conn:
        doc = queries.get_document(conn, matter_id, document_id)

    if request.url.path.endswith("/preview") and doc["file_type"] == "docx":
        if not doc["preview_path"]:
            raise HTTPException(409, "Document preview is pending")
        return FileResponse(get_settings().storage / doc["preview_path"], media_type="application/pdf")
    return FileResponse(
        get_settings().storage / doc["original_path"],
        media_type=MEDIA_TYPES[doc["file_type"]],
        filename=doc["name"],
        content_disposition_type="inline",
    )


@router.get("/chunks", response_model=list[ChunkResponse])
def list_chunks(matter_id: UUID, document_id: UUID | None = None):
    with connection() as conn:
        get_matter(conn, matter_id)
        if document_id:
            queries.get_document(conn, matter_id, document_id)
        rows = queries.list_chunks(conn, matter_id, document_id)
    return [
        row
        | {
            "page_num": str(row["source_spans"][0]["page_number"] or ""),
            "concepts": [],
        }
        for row in rows
    ]


@router.post("/documents/{document_id}/retry", status_code=202, response_model=DocumentResponse)
def retry_document(matter_id: UUID, document_id: UUID):
    with connection() as conn:
        queries.get_document(conn, matter_id, document_id)
        if not queries.retry_ingestion(conn, document_id):
            raise HTTPException(409, "Document is not eligible for retry")
        return document_response(queries.get_document(conn, matter_id, document_id))


@router.delete("/documents/{document_id}", response_model=Deleted)
def delete_document(matter_id: UUID, document_id: UUID):
    with connection() as conn:
        row = queries.delete_document(conn, matter_id, document_id)
    remove_files([row])
    return {"id": document_id, "deleted": True}
