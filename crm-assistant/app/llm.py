"""Call the local Ollama chat API with structured output and explicit failures."""

from time import perf_counter

import httpx
from app.config import AppSettings
from app.schemas import LLMResult, ModelUsage


class LLMError(RuntimeError):
    """Distinguish provider/response failures from dataset and retrieval errors."""


def chat(
    settings: AppSettings, messages: list[dict[str, str]], response_schema: dict,
    *, num_predict: int | None = None,
) -> LLMResult:
    """Request nonstreaming JSON and validate transport shape and observed usage."""
    started = perf_counter()
    payload = {
        "model": settings.ollama_model, "messages": messages,
        "format": response_schema, "stream": False, "think": False,
        "options": {"temperature": 0, "num_ctx": settings.ollama_num_ctx,
                    "num_predict": num_predict if num_predict is not None else settings.ollama_num_predict},
    }
    try:
        response = httpx.post(
            f"{str(settings.ollama_base_url).rstrip('/')}/api/chat", json=payload,
            timeout=settings.ollama_timeout_seconds, trust_env=False,
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise LLMError("Ollama timed out; check server load or OLLAMA_TIMEOUT_SECONDS") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise LLMError("Ollama model or endpoint not found; check OLLAMA_MODEL with ollama list") from exc
        raise LLMError(f"Ollama returned HTTP {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise LLMError("Cannot reach Ollama; start ollama serve and check OLLAMA_BASE_URL") from exc
    try:
        body = response.json()
        if body.get("done") is not True:
            raise LLMError("Ollama returned an incomplete response")
        if body.get("done_reason") == "length":
            raise LLMError("Ollama output was truncated; increase OLLAMA_NUM_PREDICT")
        content = body["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Ollama returned empty content")
        return LLMResult(content=content.strip(), usage=ModelUsage(
            model=settings.ollama_model, input_tokens=body.get("prompt_eval_count"),
            output_tokens=body.get("eval_count"), elapsed_ms=(perf_counter() - started) * 1000,
        ))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LLMError("Ollama returned an invalid response envelope") from exc
