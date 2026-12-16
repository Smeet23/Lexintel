"""HTTP routes for document schemas and per-document metadata: view, correct and re-run."""

from uuid import UUID

from fastapi import APIRouter, HTTPException

from lexintel.config import get_settings
from lexintel.db import connection
from lexintel.documents.queries import get_artifact, get_document
from lexintel.errors import Conflict
from lexintel.ingestion.jobs import queue_extraction
from lexintel.metadata import TYPES, describe, queries
from lexintel.metadata.schemas import DocumentMetadataResponse, MetadataCorrection, SchemaDescription
from lexintel.metadata.service import CorrectionError, apply_corrections, metadata_view
from lexintel.metadata.tasks import mark_running
from lexintel.parsing.pipeline import rebuild

router = APIRouter()


def _parsed(conn, matter_id: UUID, document_id: UUID, *, lock: bool = False) -> dict:
    get_document(conn, matter_id, document_id)
    artifact = get_artifact(conn, document_id, lock=lock)
    if artifact is None:
        raise Conflict("Document has not been parsed yet")
    return artifact


@router.get("/schemas", response_model=list[SchemaDescription])
def list_schemas():
    return [describe(key) for key in TYPES]


@router.get("/schemas/{key}", response_model=SchemaDescription)
def get_schema(key: str):
    if key not in TYPES:
        raise HTTPException(404, "Unknown document type")
    return describe(key)


@router.get("/matters/{matter_id}/documents/{document_id}/metadata", response_model=DocumentMetadataResponse)
def get_metadata(matter_id: UUID, document_id: UUID):
    with connection() as conn:
        return metadata_view(_parsed(conn, matter_id, document_id))


@router.patch("/matters/{matter_id}/documents/{document_id}/metadata", response_model=DocumentMetadataResponse)
def correct_metadata(matter_id: UUID, document_id: UUID, body: MetadataCorrection):
    with connection() as conn:
        artifact = _parsed(conn, matter_id, document_id, lock=True)
        try:
            artifact, changed = apply_corrections(
                artifact, rebuild=rebuild, document_type=body.type, subtype=body.subtype, fields=body.fields
            )
        except CorrectionError as error:
            raise HTTPException(422, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, "The document could not be restructured for that type") from error
        queries.save_artifact(conn, document_id, artifact)
        # A new type has new fields: the worker extracts them with the model.
        if (
            changed
            and get_settings().answer_url
            and get_settings().metadata_model
            and queue_extraction(conn, document_id)
        ):
            mark_running(conn, document_id, artifact)
        return metadata_view(artifact)


@router.post(
    "/matters/{matter_id}/documents/{document_id}/metadata/rerun",
    status_code=202,
    response_model=DocumentMetadataResponse,
)
def rerun_metadata(matter_id: UUID, document_id: UUID):
    if not get_settings().answer_url or not get_settings().metadata_model:
        raise HTTPException(409, "Metadata extraction model is not configured")
    with connection() as conn:
        artifact = _parsed(conn, matter_id, document_id, lock=True)
        # The worker runs it; the job row is the queue, so a restart cannot strand it.
        if not queue_extraction(conn, document_id):
            raise HTTPException(409, "Metadata extraction is already queued or running")
        mark_running(conn, document_id, artifact)
    return metadata_view(artifact)
