"""Object storage for scraped judgment PDFs.

PDFs are stored on Cloudflare R2, which exposes an S3-compatible API, so the
scraper uploads through boto3. Configuration comes from the environment:

``R2_ACCOUNT_ID``       Cloudflare account ID (required)
``R2_ACCESS_KEY_ID``    R2 access key ID (required)
``R2_SECRET_ACCESS_KEY`` R2 secret access key (required)
``R2_BUCKET``           Bucket name (required)
``R2_PREFIX``           Optional key prefix, for example ``judgments``. Keys are
                        ``{prefix}/{filename}``; without a prefix, ``{filename}``.
``R2_ENDPOINT_URL``     Overrides the account endpoint. Points at a local S3
                        emulator such as MinIO when set.
``R2_PUBLIC_BASE_URL``  Optional public bucket URL. When set, each manifest entry
                        gets an ``r2_url`` pointing at the uploaded PDF.

A key is ``{prefix}/{filename}`` inside the bucket; without a prefix it is just
``{filename}``. Filenames are the court's own, so a scraped PDF and an object
uploaded later with ``--sync`` share the same key.

Variables are read from the process environment. The scraper also loads an ``.env``
file from its working directory (``apps/api`` when run through ``pnpm scrape``) via
:func:`load_dotenv`, without overriding anything already exported in the shell.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import os
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator

try:
    import boto3
    import botocore.exceptions
    from botocore.config import Config as BotoConfig
except ModuleNotFoundError:  # pragma: no cover - exercised only without the storage group
    boto3 = None  # type: ignore[assignment]
    BotoConfig = None  # type: ignore[assignment]

    class _BotoCoreError(Exception):
        pass

    class _ClientError(_BotoCoreError):
        response: dict = {}

    BotoCoreError = _BotoCoreError
    ClientError = _ClientError
else:
    BotoCoreError = botocore.exceptions.BotoCoreError
    ClientError = botocore.exceptions.ClientError

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT_TEMPLATE = "https://{account_id}.r2.cloudflarestorage.com"


class StorageError(RuntimeError):
    """R2 rejected an upload or could not be reached."""


def _require_boto3() -> None:
    if boto3 is None:
        raise StorageError(
            "boto3 is not installed; run the scraper with the storage dependency group "
            "(uv run --group storage) or pass --no-r2"
        )


@dataclass(frozen=True)
class R2Config:
    """Connection settings for one R2 bucket."""

    account_id: str
    access_key_id: str
    secret_access_key: str
    bucket: str
    prefix: str = ""
    endpoint_url: str = ""
    public_base_url: str = ""

    @classmethod
    def from_env(cls) -> "R2Config | None":
        """Build a config from the environment, or ``None`` when R2 is not configured.

        A partially configured environment raises ``StorageError`` so a missing
        variable is reported instead of silently falling back to local disk.
        """
        values = {
            "account_id": os.getenv("R2_ACCOUNT_ID", "").strip(),
            "access_key_id": os.getenv("R2_ACCESS_KEY_ID", "").strip(),
            "secret_access_key": os.getenv("R2_SECRET_ACCESS_KEY", "").strip(),
            "bucket": os.getenv("R2_BUCKET", "").strip(),
        }
        if not any(values.values()):
            return None
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise StorageError("R2 is partially configured; missing " + ", ".join(f"R2_{n.upper()}" for n in missing))
        return cls(
            **values,
            prefix=_clean_prefix(os.getenv("R2_PREFIX", "")),
            endpoint_url=os.getenv("R2_ENDPOINT_URL", "").strip(),
            public_base_url=os.getenv("R2_PUBLIC_BASE_URL", "").strip().rstrip("/"),
        )

    @property
    def resolved_endpoint(self) -> str:
        if self.endpoint_url:
            return self.endpoint_url
        return DEFAULT_ENDPOINT_TEMPLATE.format(account_id=self.account_id)


def _clean_prefix(value: str) -> str:
    """Normalise a prefix so it never carries leading, trailing, or doubled slashes."""
    value = value.strip().strip("/")
    parts = [part for part in value.split("/") if part]
    return "/".join(parts)


def object_key(filename: str, prefix: str = "") -> str:
    """Return the full R2 key for a filename, applying an optional prefix."""
    name = PurePosixPath(filename).name
    if not name or name in (".", ".."):
        raise ValueError("filename must name a single object")
    parts = [part for part in (_clean_prefix(prefix), name) if part]
    return "/".join(parts)


class R2Storage:
    """Uploads and inspects objects in one R2 bucket."""

    def __init__(self, config: R2Config, client: Any | None = None) -> None:
        _require_boto3()
        self._config = config
        self._client = client or boto3.client(
            "s3",
            endpoint_url=config.resolved_endpoint,
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name="auto",
            config=BotoConfig(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
        )

    @property
    def config(self) -> R2Config:
        return self._config

    def upload(self, key: str, data: bytes, content_type: str = "application/pdf") -> str:
        """Put an object at ``key`` and return the key.

        Uploads are limited to the PDF and JSON content types the scraper writes,
        so a caller cannot smuggle an arbitrary object into the bucket.
        """
        if content_type not in ("application/pdf", "application/json"):
            raise ValueError(f"unsupported content type: {content_type}")
        try:
            self._client.put_object(
                Bucket=self._config.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
        except (ClientError, BotoCoreError, OSError) as error:
            raise StorageError(f"Upload failed for {key}: {error}") from error
        return key

    def exists(self, key: str) -> bool:
        """Return whether an object already exists in the bucket."""
        try:
            self._client.head_object(Bucket=self._config.bucket, Key=key)
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                return False
            raise StorageError(f"Unable to check {key}: {error}") from error
        except (ClientError, BotoCoreError, OSError) as error:
            raise StorageError(f"Unable to check {key}: {error}") from error
        return True

    def existing_keys(self, prefix: str = "") -> set[str]:
        """Return every key under ``prefix`` with one paginated listing.

        Cheaper than calling :meth:`exists` per object: a sync over thousands of
        PDFs costs a handful of ``GET``s instead of one ``HEAD`` per file.
        """
        try:
            return set(self.iter_keys(prefix))
        except (ClientError, BotoCoreError, OSError) as error:
            raise StorageError(f"Unable to list {self._config.bucket}/{prefix}: {error}") from error

    def upload_many(
        self,
        items: Iterable[tuple[str, bytes]],
        content_type: str = "application/pdf",
        concurrency: int = 8,
    ) -> tuple[list[str], list[tuple[str, StorageError]]]:
        """Upload ``(key, data)`` pairs in parallel.

        Returns ``(uploaded, failed)`` where ``failed`` holds ``(key, error)`` pairs.
        Input order is preserved in both results. boto3 clients are thread-safe, so
        the work is spread over a thread pool; each thread still waits on the
        network, which is where the time goes.
        """
        if content_type not in ("application/pdf", "application/json"):
            raise ValueError(f"unsupported content type: {content_type}")
        items = list(items)
        if not items:
            return [], []
        workers = max(1, min(concurrency, len(items)))
        uploaded: list[str] = []
        failed: list[tuple[str, StorageError]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.upload, key, data, content_type): key for key, data in items}
            for future in futures:
                key = futures[future]
                try:
                    uploaded.append(future.result())
                except StorageError as error:
                    failed.append((key, error))
        return uploaded, failed

    def public_url(self, key: str) -> str:
        """Return a public URL for ``key`` when a public base URL is configured."""
        if not self._config.public_base_url:
            return ""
        return f"{self._config.public_base_url}/{key}"

    def iter_keys(self, prefix: str | None = None) -> Iterator[str]:
        """Yield every key in the bucket under ``prefix`` (the configured prefix by default)."""
        prefix = self._config.prefix if prefix is None else prefix
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self._config.bucket, Prefix=prefix):
            contents = page.get("Contents", [])
            for item in contents:
                key = item.get("Key", "")
                if key:
                    yield key


def load_dotenv(path: Path | None = None) -> int:
    """Load ``KEY=VALUE`` lines from an ``.env`` file into the environment.

    Returns the number of variables set. Existing environment variables win, so an
    exported value overrides the file. Blank lines and ``#`` comments are ignored;
    a value may be wrapped in single or double quotes. An optional ``export `` prefix
    is accepted. Nothing happens when the file does not exist.
    """
    path = path if path is not None else Path.cwd() / ".env"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    applied = 0
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if not name or name in os.environ:
            continue
        os.environ[name] = value
        applied += 1
    return applied


def load_storage() -> "R2Storage | None":
    """Return an R2 client when configured, or ``None`` when storage is local-only.

    Raises ``StorageError`` when the environment names R2 but is incomplete.
    Reads an ``.env`` file from the working directory first; exported variables win.
    """
    load_dotenv()
    config = R2Config.from_env()
    if config is None:
        return None
    return R2Storage(config)


def describe(config: R2Config) -> str:
    """Return a human-readable target description for logs and the CLI summary."""
    target = config.resolved_endpoint
    if config.prefix:
        target = f"{target}/{config.bucket}/{config.prefix}"
    else:
        target = f"{target}/{config.bucket}"
    return target


# Keep the public surface small and explicit for type checkers and tests.
__all__ = [
    "DEFAULT_ENDPOINT_TEMPLATE",
    "ClientError",
    "R2Config",
    "R2Storage",
    "StorageError",
    "describe",
    "load_dotenv",
    "load_storage",
    "object_key",
]
