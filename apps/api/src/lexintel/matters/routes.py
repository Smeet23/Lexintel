"""HTTP routes for matters: create with files, list, inspect, cancel processing, follow progress, delete."""

import asyncio
import json
import time
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from lexintel.db import connection
from lexintel.documents.files import incoming, remove_files, save_files
from lexintel.documents.queries import list_documents
from lexintel.documents.status import ACTIVE, matter_response, progress_snapshot
from lexintel.http.schemas import Deleted
from lexintel.matters import queries
from lexintel.matters.schemas import CancelResponse, CreatedMatterResponse, MatterResponse

router = APIRouter(prefix="/matters")


@router.post("", status_code=201, response_model=CreatedMatterResponse)
def create_matter(name: str = Form(..., min_length=1, max_length=200), files: list[UploadFile] = File(...)):
    name = name.strip()
    if not name:
        raise HTTPException(422, "Matter name is required")
    matter, documents = save_files([incoming(file) for file in files], name=name)
    return matter_response(matter, documents) | {"task_ids": [doc["task_id"] for doc in documents]}


@router.get("", response_model=list[MatterResponse])
def list_matters():
    with connection() as conn:
        return [matter_response(matter, list_documents(conn, matter["id"])) for matter in queries.list_matters(conn)]


@router.get("/{matter_id}", response_model=MatterResponse)
@router.get("/{matter_id}/status", response_model=MatterResponse)
def get_matter(matter_id: UUID):
    with connection() as conn:
        return matter_response(queries.get_matter(conn, matter_id), list_documents(conn, matter_id))


@router.post("/{matter_id}/cancel", response_model=CancelResponse)
def cancel_matter(matter_id: UUID):
    with connection() as conn:
        queries.get_matter(conn, matter_id)
        cancelled = queries.cancel_jobs(conn, matter_id, list(ACTIVE | {"awaiting_index"}))
        return {
            "id": matter_id,
            "cancelled": cancelled > 0,
            "status": matter_response({"id": matter_id}, list_documents(conn, matter_id))["status"],
        }


@router.delete("/{matter_id}", response_model=Deleted)
def delete_matter(matter_id: UUID):
    with connection() as conn:
        files = queries.delete_matter(conn, matter_id)
    remove_files(files)
    return {"id": matter_id, "deleted": True}


def _progress(matter_id: UUID):
    with connection() as conn:
        return progress_snapshot(list_documents(conn, matter_id))


@router.get("/{matter_id}/progress")
async def stream_progress(matter_id: UUID, request: Request):
    await run_in_threadpool(get_matter, matter_id)

    async def events():
        yield "event: connected\ndata: {}\n\n"
        last = None
        last_send = time.monotonic()
        while not await request.is_disconnected():
            progress = await run_in_threadpool(_progress, matter_id)
            if progress is None:
                break
            if progress != last:
                yield f"event: progress\ndata: {json.dumps(progress)}\n\n"
                last, last_send = progress, time.monotonic()
            elif time.monotonic() - last_send >= 15:
                yield ": keepalive\n\n"
                last_send = time.monotonic()
            if progress["stage"] in {"ready", "error"}:
                break
            await asyncio.sleep(1)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
