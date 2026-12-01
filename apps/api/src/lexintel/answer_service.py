"""Host-only answer generation through the local Codex CLI and its signed-in subscription.

The service runs `codex exec` once per request in an empty temporary directory with a
read-only sandbox, the user's Codex config ignored, and a JSON schema for the reply.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

CODEX = os.getenv("LEXINTEL_CODEX_BIN", "codex")
MODEL = os.getenv("LEXINTEL_CODEX_MODEL", "")
EFFORT = os.getenv("LEXINTEL_CODEX_EFFORT", "low")
TIMEOUT = float(os.getenv("LEXINTEL_CODEX_TIMEOUT", "120"))
STRUCTURED_TIMEOUT = float(os.getenv("LEXINTEL_CODEX_STRUCTURED_TIMEOUT", "240"))
SLOTS = BoundedSemaphore(int(os.getenv("LEXINTEL_CODEX_CONCURRENCY", "2")))
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answerable", "claims"],
    "properties": {
        "answerable": {"type": "boolean"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "citations", "quote"],
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                    "quote": {"type": "string"},
                },
            },
        },
    },
}
PREAMBLE = (
    "You are a text-only answer generator. Do not run commands, read files or use tools. "
    "Reply with the JSON object only.\n\n"
)

app = FastAPI(title="LexIntel Codex answers")


class GenerateRequest(BaseModel):
    messages: list[dict[str, str]]
    max_tokens: int = Field(default=1024, ge=1, le=4096)


def _prompt(messages):
    return PREAMBLE + "\n\n".join(f"{m.get('role', 'user').upper()}:\n{m.get('content', '')}" for m in messages)


def _tokens(log):
    match = re.search(r"tokens used\s*\n\s*([\d,]+)", log)
    return int(match.group(1).replace(",", "")) if match else 0


def _model(log):
    match = re.search(r"^model:\s*(\S+)", log, re.MULTILINE)
    return f"codex:{match.group(1)}" if match else "codex"


@app.get("/health")
def health():
    return {"ready": shutil.which(CODEX) is not None, "backend": "codex"}


class StructuredRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=200_000)
    schema_: dict = Field(alias="schema")


@app.post("/generate")
def generate(request: GenerateRequest):
    return _run(_prompt(request.messages), SCHEMA)


@app.post("/structured")
def structured(request: StructuredRequest):
    """One JSON object conforming to the caller's schema, used for metadata extraction."""
    return _run(PREAMBLE + request.prompt, request.schema_, timeout=STRUCTURED_TIMEOUT)


def _run(prompt, output_schema, timeout=None):
    with SLOTS, TemporaryDirectory(prefix="lexintel-codex-") as work:
        schema, output = Path(work, "schema.json"), Path(work, "answer.json")
        schema.write_text(json.dumps(output_schema))
        command = [
            CODEX,
            "exec",
            "-s",
            "read-only",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-user-config",
            "-c",
            f"model_reasoning_effort={EFFORT}",
            "--output-schema",
            str(schema),
            "-o",
            str(output),
            "-C",
            work,
            "-",
        ]
        if MODEL:
            command[2:2] = ["-m", MODEL]
        started = perf_counter()
        try:
            run = subprocess.run(
                command, input=prompt, capture_output=True, text=True, timeout=timeout or TIMEOUT, cwd=work
            )
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "Codex timed out") from None
        log = run.stdout + run.stderr
        if run.returncode != 0 or not output.exists():
            raise HTTPException(502, f"Codex failed ({run.returncode})")
        return {
            "text": output.read_text(),
            "model": _model(log),
            "prompt_tokens": _tokens(log),
            "completion_tokens": 0,
            "seconds": perf_counter() - started,
        }
