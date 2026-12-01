"""Receive uploaded files: validate, stage, record and store them; remove them on delete."""

import codecs
import os
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from uuid import UUID, uuid4
from zipfile import BadZipFile, ZipFile

from lexintel.config import get_settings
from lexintel.db import connection
from lexintel.documents import queries
from lexintel.errors import Invalid, TooLarge, UnsupportedMedia
from lexintel.matters.queries import create_matter, lock_matter


@dataclass(frozen=True)
class IncomingFile:
    """An uploaded file as received over HTTP: its client-side name, declared size and stream."""

    filename: str | None
    size: int | None
    stream: BinaryIO


def incoming(upload) -> IncomingFile:
    """Adapt an uploaded file object with `filename`, `size` and `file` (e.g. FastAPI's UploadFile)."""
    return IncomingFile(upload.filename, upload.size, upload.file)


@dataclass(frozen=True)
class Upload:
    filename: str
    kind: str
    digest: str
    path: Path


def validate_format(path: Path, kind: str) -> None:
    with path.open("rb") as stream:
        prefix = stream.read(1024)
    if kind == "pdf":
        if not prefix.startswith(b"%PDF-"):
            raise UnsupportedMedia("PDF header is missing")
    elif kind == "docx":
        try:
            with ZipFile(path) as archive:
                entries = archive.infolist()
                names = {item.filename for item in entries}
                if (
                    len(entries) > 2000
                    or sum(item.file_size for item in entries) > 200 * 1024 * 1024
                    or len(names) != len(entries)
                ):
                    raise TooLarge("DOCX archive exceeds supported limits")
                if not {"[Content_Types].xml", "word/document.xml"} <= names:
                    raise UnsupportedMedia("Invalid DOCX structure")
        except BadZipFile as error:
            raise UnsupportedMedia("Invalid DOCX archive") from error
    else:
        decoder = codecs.getincrementaldecoder("utf-8-sig")()
        try:
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    if b"\0" in block:
                        raise ValueError("NUL in text")
                    decoder.decode(block)
                decoder.decode(b"", final=True)
        except (ValueError, UnicodeDecodeError) as error:
            raise UnsupportedMedia("Plain text uploads must be UTF-8") from error


def stage_file(file: IncomingFile, cleanup: ExitStack) -> Upload:
    settings = get_settings()
    filename = Path((file.filename or "").replace("\\", "/")).name
    kind = Path(filename).suffix.lower().lstrip(".")
    if kind not in {"pdf", "docx", "txt"}:
        raise UnsupportedMedia("Supported formats are PDF, DOCX, and UTF-8 text")
    if len(filename) > 255:
        raise Invalid("Filename exceeds 255 characters")
    if file.size and file.size > settings.max_upload_bytes:
        raise TooLarge("File exceeds the 50 MiB upload limit")

    settings.storage.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=settings.storage, prefix=".upload-", delete=False) as target:
        path = Path(target.name)
        cleanup.callback(path.unlink, missing_ok=True)
        digest = sha256()
        size = 0
        while block := file.stream.read(1024 * 1024):
            size += len(block)
            if size > settings.max_upload_bytes:
                raise TooLarge("File exceeds the 50 MiB upload limit")
            digest.update(block)
            target.write(block)
        if not size:
            raise Invalid("File is empty")
    validate_format(path, kind)
    return Upload(filename, kind, digest.hexdigest(), path)


def record_upload(conn, matter_id: UUID, upload: Upload, created_paths: list[Path]):
    identifier = uuid4()
    basename = f"{identifier}.{upload.kind}"
    if not queries.insert_document(conn, identifier, matter_id, upload.filename, upload.kind, upload.digest, basename):
        return queries.get_document(conn, matter_id, queries.find_by_digest(conn, matter_id, upload.digest))

    path = get_settings().storage / basename
    os.replace(upload.path, path)
    created_paths.append(path)
    queries.queue_ingestion(conn, identifier)
    return queries.get_document(conn, matter_id, identifier)


def save_files(files: list[IncomingFile], *, matter_id: UUID | None = None, name: str | None = None):
    """Store the files in a new matter (`name`) or an existing one (`matter_id`); return (matter, documents)."""
    if not 1 <= len(files) <= get_settings().max_upload_files:
        raise Invalid("Upload between 1 and 20 files")
    created_paths = []
    with ExitStack() as cleanup:
        uploads = [stage_file(file, cleanup) for file in files]
        try:
            with connection() as conn:
                matter = create_matter(conn, name) if matter_id is None else lock_matter(conn, matter_id)
                documents = [record_upload(conn, matter["id"], upload, created_paths) for upload in uploads]
        except Exception:
            for path in created_paths:
                path.unlink(missing_ok=True)
            raise
    return matter, list({doc["id"]: doc for doc in documents}.values())


def remove_files(rows) -> None:
    for row in rows:
        for key in ("original_path", "preview_path"):
            if filename := row[key]:
                (get_settings().storage / filename).unlink(missing_ok=True)
