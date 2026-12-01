"""Runtime configuration, read from the environment on first use (see apps/api/.env.example)."""

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://lexintel:lexintel-local@127.0.0.1/lexintel"
    storage: Path = Path("/var/lib/lexintel/files")
    max_upload_bytes: int = 50 * 1024 * 1024
    max_upload_files: int = 20
    max_pdf_pages: int = 250
    parser_timeout: int = 600
    lease_seconds: int = 90
    max_attempts: int = 3
    ocr_languages: str = "eng+hin"
    answer_url: str = ""
    answer_timeout: float = 60
    ranker_url: str = ""
    # Browser origins allowed to call the API (the web app).
    cors_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    # Metadata extraction calls the answer service once or twice per document while it is parsed.
    metadata_model: bool = True
    metadata_timeout: float = 240
    # The Codex answer service (lexintel.codex.service), which runs on the host.
    codex_bin: str = "codex"
    codex_model: str = ""
    codex_effort: str = "low"
    codex_timeout: float = 120
    codex_structured_timeout: float = 240
    codex_concurrency: int = 2

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        default = cls()
        return cls(
            database_url=env.get("DATABASE_URL", default.database_url),
            storage=Path(env.get("LEXINTEL_STORAGE", str(default.storage))),
            ocr_languages=env.get("LEXINTEL_OCR_LANGUAGES", default.ocr_languages),
            answer_url=env.get("LEXINTEL_ANSWER_URL", default.answer_url),
            answer_timeout=float(env.get("LEXINTEL_ANSWER_TIMEOUT", default.answer_timeout)),
            ranker_url=env.get("LEXINTEL_RANKER_URL", default.ranker_url),
            cors_origins=tuple(
                origin.strip()
                for origin in env.get("LEXINTEL_CORS_ORIGINS", ",".join(default.cors_origins)).split(",")
                if origin.strip()
            ),
            metadata_model=env.get("LEXINTEL_METADATA_MODEL", "1") == "1",
            metadata_timeout=float(env.get("LEXINTEL_METADATA_TIMEOUT", default.metadata_timeout)),
            codex_bin=env.get("LEXINTEL_CODEX_BIN", default.codex_bin),
            codex_model=env.get("LEXINTEL_CODEX_MODEL", default.codex_model),
            codex_effort=env.get("LEXINTEL_CODEX_EFFORT", default.codex_effort),
            codex_timeout=float(env.get("LEXINTEL_CODEX_TIMEOUT", default.codex_timeout)),
            codex_structured_timeout=float(
                env.get("LEXINTEL_CODEX_STRUCTURED_TIMEOUT", default.codex_structured_timeout)
            ),
            codex_concurrency=int(env.get("LEXINTEL_CODEX_CONCURRENCY", default.codex_concurrency)),
        )


_current: Settings | None = None


def get_settings() -> Settings:
    global _current
    if _current is None:
        _current = Settings.from_env()
    return _current


@contextmanager
def override(**changes) -> Iterator[Settings]:
    """Replace settings for the duration of the block (for tests)."""
    global _current
    previous = get_settings()
    _current = replace(previous, **changes)
    try:
        yield _current
    finally:
        _current = previous


def embedding_key() -> str:
    """The OpenRouter key when paid indexing is enabled, else "". Read on every call, never cached."""
    if os.getenv("LEXINTEL_PAID_INDEXING") != "1":
        return ""
    key_file = os.getenv("OPENROUTER_API_KEY_FILE")
    if key_file:
        return Path(key_file).read_text().strip()
    return os.getenv("OPENROUTER_API_KEY", "").strip()
