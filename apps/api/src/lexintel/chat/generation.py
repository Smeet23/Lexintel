"""Ask the Codex answer service for a grounded answer and verify it against the passages."""

import httpx

from lexintel.chat.grounding import Result, build_prompt, parse_output, verify
from lexintel.config import get_settings


def generate(question: str, sources: list[dict]) -> tuple[Result, str, int]:
    """Return (verified result, model name, tokens used)."""
    with httpx.Client(timeout=get_settings().answer_timeout, trust_env=False) as client:
        response = client.post(
            f"{get_settings().answer_url.rstrip('/')}/generate",
            json={
                "messages": build_prompt(question, sources),
                "max_tokens": 1024,
            },
        )
        response.raise_for_status()
        data = response.json()
    model = data["model"]
    tokens = data["prompt_tokens"] + data["completion_tokens"]
    if not isinstance(model, str) or type(tokens) is not int or tokens < 0:
        raise ValueError("Invalid generation response")
    try:
        result = verify(parse_output(data["text"]), sources)
    except (ValueError, TypeError):
        result = Result("error")
    return result, model, tokens
