"""Host-only MLX generation service; model weights must already be cached."""

from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter
import os

from fastapi import FastAPI
from pydantic import BaseModel, Field


@asynccontextmanager
async def lifespan(app):
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    app.state.model_name = os.getenv(
        "LEXINTEL_ANSWER_MODEL", "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    )
    path = snapshot_download(app.state.model_name, local_files_only=True)
    app.state.model, app.state.tokenizer = load(path)
    app.state.lock = Lock()
    yield


app = FastAPI(title="LexIntel local answers", lifespan=lifespan)


class GenerateRequest(BaseModel):
    messages: list[dict[str, str]]
    max_tokens: int = Field(default=1024, ge=1, le=4096)


@app.get("/health")
def health():
    return {"models_ready": hasattr(app.state, "model"), "model": getattr(app.state, "model_name", None)}


@app.post("/generate")
def generate(request: GenerateRequest):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    with app.state.lock:
        started = perf_counter()
        tokenizer = app.state.tokenizer
        prompt = tokenizer.apply_chat_template(request.messages, tokenize=True, add_generation_prompt=True)
        parts = []
        completion_tokens = 0
        for response in stream_generate(
            app.state.model, tokenizer, prompt, max_tokens=request.max_tokens,
            sampler=make_sampler(temp=0),
        ):
            parts.append(response.text)
            completion_tokens = response.generation_tokens
        return {
            "text": "".join(parts), "model": app.state.model_name,
            "prompt_tokens": len(prompt), "completion_tokens": completion_tokens,
            "seconds": perf_counter() - started,
        }
