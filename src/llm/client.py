
"""Unified LLM + embedding interface.

No other module talks to an LLM provider directly.
"""

from __future__ import annotations

from collections import OrderedDict
from email.utils import parsedate_to_datetime
import json
import logging
import re
import threading
import time
from typing import Any, Callable, TypeVar

import requests
from json_repair import repair_json

import llm_config
import settings


T = TypeVar("T")

_EMBEDDER: Any | None = None
_EMBEDDER_MODEL_NAME: str | None = None
_EMBEDDER_LOCK = threading.Lock()
_EMBED_CACHE_LOCK = threading.RLock()
_EMBED_CACHE: OrderedDict[tuple[str, str], list[float]] = OrderedDict()

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------
# CHAT COMPLETION
# ---------------------------------------------------------

def chat(
    role: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    json_mode: bool = False,
    max_tokens: int = 1000,
    return_finish_reason: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> str | tuple[str, str | None]:
    """Send a chat completion using the model configured for role."""

    cfg = llm_config.get_model_config(role)

    return _with_retry(
        _call_provider,
        cfg,
        messages,
        temperature,
        json_mode,
        max_tokens,
        return_finish_reason,
        response_schema,
    )


# ---------------------------------------------------------
# JSON CHAT COMPLETION
# ---------------------------------------------------------

def chat_json(
    role: str,
    messages: list[dict[str, str]],
    schema_hint: str = "",
    temperature: float = 0.0,
    max_tokens: int = 1000,
    retry_max_tokens: int | None = None,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call chat() in JSON or JSON-Schema mode and return a dictionary.

    Recovery order:
    1. Parse standard JSON.
    2. Attempt local JSON repair.
    3. Retry with a larger output budget if truncated.
    4. Retry once with a JSON repair prompt if parsing fails.

    Schema and application-level validation should still be performed
    by the calling module after this function returns.
    """

    prepared_messages = _inject_schema_hint(messages, schema_hint)

    last_error: Exception | None = None
    last_raw = ""

    current_max_tokens = max(1, int(max_tokens))

    retry_limit = max(
        current_max_tokens,
        int(retry_max_tokens or current_max_tokens),
    )

    for attempt in range(2):

        chat_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "json_mode": True,
            "max_tokens": current_max_tokens,
            "return_finish_reason": True,
        }

        if response_schema is not None:
            chat_kwargs["response_schema"] = response_schema

        response = chat(
            role,
            prepared_messages,
            **chat_kwargs,
        )

        if isinstance(response, tuple):
            raw, finish_reason = response
        else:
            raw, finish_reason = response, None

        last_raw = raw or ""
        cleaned = _strip_markdown_fences(last_raw)

        finish_reason_normalized = str(
            finish_reason or ""
        ).lower()

        # -------------------------------------------------
        # Handle output truncation
        # -------------------------------------------------

        if finish_reason_normalized == "length":

            # Do not attempt JSON parsing or repair if there is
            # no visible response content.
            if not cleaned:
                last_error = ValueError(
                    f"Model '{role}' exhausted its output-token "
                    f"budget ({current_max_tokens}) without "
                    "returning visible content."
                )

            # Retry with a larger output budget when available.
            if (
                attempt == 0
                and retry_limit > current_max_tokens
            ):
                logger.warning(
                    "LLM response for role '%s' reached the "
                    "token limit (%d tokens). Retrying with "
                    "%d tokens.",
                    role,
                    current_max_tokens,
                    retry_limit,
                )

                current_max_tokens = retry_limit
                continue

            if not cleaned:
                raise last_error

            logger.warning(
                "LLM response for role '%s' may be truncated "
                "at %d output tokens.",
                role,
                current_max_tokens,
            )

        # -------------------------------------------------
        # STEP 1: Standard JSON parsing
        # -------------------------------------------------

        parsed: Any = None

        try:
            parsed = json.loads(cleaned)

        except (json.JSONDecodeError, TypeError) as exc:

            last_error = exc

            logger.warning(
                "Invalid JSON from role '%s' (attempt %d/2). "
                "Finish reason: %s. Error: %s",
                role,
                attempt + 1,
                finish_reason,
                exc,
            )

            # -------------------------------------------------
            # STEP 2: Attempt local JSON repair
            # -------------------------------------------------

            if cleaned:

                try:
                    repaired = repair_json(
                        cleaned,
                        return_objects=True,
                    )

                    if isinstance(repaired, dict):
                        parsed = repaired

                        logger.warning(
                            "Successfully repaired malformed JSON "
                            "locally for role '%s' on attempt %d. "
                            "No additional LLM call required.",
                            role,
                            attempt + 1,
                        )

                    else:
                        logger.warning(
                            "Local JSON repair did not produce "
                            "a dictionary for role '%s'. Got: %s",
                            role,
                            type(repaired).__name__,
                        )

                except Exception as repair_exc:
                    logger.warning(
                        "Local JSON repair failed for role '%s': %s",
                        role,
                        repair_exc,
                    )

            # Raw responses can contain customer data.
            # Enable only temporarily for local debugging.
            if getattr(
                settings,
                "LLM_DEBUG_RAW_RESPONSES",
                False,
            ):
                logger.error(
                    "Raw model response (role=%s, attempt=%d):\n%s",
                    role,
                    attempt + 1,
                    last_raw,
                )

        # -------------------------------------------------
        # STEP 3: Validate parsed result type
        # -------------------------------------------------

        if isinstance(parsed, dict):

            # Never accept a repaired or parsed object from a
            # response explicitly marked as truncated.
            if finish_reason_normalized == "length":
                last_error = ValueError(
                    f"JSON response for role '{role}' reached "
                    f"the {current_max_tokens}-token output limit."
                )

                if attempt == 0:
                    logger.warning(
                        "Discarding potentially truncated JSON "
                        "for role '%s'; retrying.",
                        role,
                    )
                    continue

                raise last_error

            return parsed

        if parsed is not None:
            last_error = ValueError(
                f"Expected JSON object (dict), "
                f"got {type(parsed).__name__}"
            )

        # -------------------------------------------------
        # STEP 4: Retry the model once
        # -------------------------------------------------

        if attempt == 0:

            repair_prompt = (
                "Your previous response was not valid JSON. "
                f"Parsing error: {last_error}. "
                "Regenerate the COMPLETE response from the original "
                "instructions and source data. "
                "Return exactly one valid JSON object. "
                "Preserve all required fields and the requested schema. "
                "Ensure every object and array is properly closed. "
                "Do not copy malformed JSON blindly. "
                "Do not include Markdown fences or explanations. "
                "Return JSON only."
            )

            prepared_messages = [
                *prepared_messages,
                {
                    "role": "assistant",
                    "content": last_raw,
                },
                {
                    "role": "user",
                    "content": repair_prompt,
                },
            ]

    raise ValueError(
        f"Failed to parse JSON response from role '{role}' "
        f"after 2 attempts: {last_error}"
    ) from last_error


# ---------------------------------------------------------
# EMBEDDINGS
# ---------------------------------------------------------

def embed(texts: list[str]) -> list[list[float]]:
    """Generate normalized embeddings, batching misses and caching repeated text."""

    if not texts:
        return []

    model_name = llm_config.get_embedding_model_name()
    cache_size = max(0, int(getattr(settings, "LLM_EMBED_CACHE_SIZE", 1024)))
    results: list[list[float] | None] = [None] * len(texts)
    missing: list[str] = []
    missing_set: set[str] = set()

    with _EMBED_CACHE_LOCK:
        for index, text in enumerate(texts):
            key = (model_name, text)
            cached = _EMBED_CACHE.get(key)
            if cached is not None:
                _EMBED_CACHE.move_to_end(key)
                results[index] = cached
            elif text not in missing_set:
                missing_set.add(text)
                missing.append(text)

        if missing:
            model = _get_embedder()
            batch_size = max(
                1,
                int(getattr(
                    settings,
                    "LLM_EMBED_BATCH_SIZE",
                    getattr(llm_config, "EMBED_BATCH_SIZE", 32),
                )),
            )
            vectors = model.encode(
                missing,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for text, vector in zip(missing, vectors):
                value = vector.tolist()
                if cache_size:
                    key = (model_name, text)
                    _EMBED_CACHE[key] = value
                    _EMBED_CACHE.move_to_end(key)
                # Fill every duplicate occurrence in the caller's order.
                for index, candidate in enumerate(texts):
                    if candidate == text and results[index] is None:
                        results[index] = value
            while len(_EMBED_CACHE) > cache_size:
                _EMBED_CACHE.popitem(last=False)

    return [value for value in results if value is not None]


def warm_embedder() -> None:
    """Load the configured model without encoding a request-specific string."""
    _get_embedder()


# ---------------------------------------------------------
# RETRY HANDLING
# ---------------------------------------------------------

def _with_retry(
    fn: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> T:
    """Retry transient provider failures using exponential backoff.

    Retries:
    - HTTP 408, 429
    - HTTP 500, 502, 503, 504
    - Connection errors
    - Timeout errors

    Respects Retry-After when available.
    """

    max_retries = max(
        0,
        int(getattr(settings, "LLM_MAX_RETRIES", 3)),
    )

    backoff_base = max(
        0.0,
        float(getattr(settings, "LLM_BACKOFF_BASE_SEC", 1.0)),
    )

    max_backoff = max(
        0.0,
        float(getattr(settings, "LLM_MAX_BACKOFF_SEC", 60.0)),
    )

    attempt = 0

    while True:
        try:
            return fn(*args, **kwargs)

        except Exception as exc:

            retry_after = _extract_retry_after(exc)

            if (
                not _is_retryable_error(exc, retry_after)
                or attempt >= max_retries
            ):
                raise

            if retry_after is not None and retry_after > max_backoff:
                logger.error(
                    "Provider asked for a %.0fs wait "
                    "(> LLM_MAX_BACKOFF_SEC=%.0f); "
                    "not retrying: %s",
                    retry_after,
                    max_backoff,
                    str(exc)[:400],
                )
                raise

            if retry_after is not None:
                sleep_sec = retry_after
            else:
                sleep_sec = backoff_base * (2 ** attempt)

            sleep_sec = min(
                max(0.0, sleep_sec),
                max_backoff,
            )

            attempt += 1

            status = getattr(
                getattr(exc, "response", None),
                "status_code",
                None,
            )

            logger.warning(
                "LLM call failed (%s%s); retry %d/%d in %.1fs "
                "(Retry-After=%s): %s",
                type(exc).__name__,
                f" {status}" if status else "",
                attempt,
                max_retries,
                sleep_sec,
                retry_after,
                str(exc)[:300],
            )

            time.sleep(sleep_sec)


# ---------------------------------------------------------
# PROVIDER REQUEST
# ---------------------------------------------------------

def _call_provider(
    cfg: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float,
    json_mode: bool,
    max_tokens: int,
    return_finish_reason: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> str | tuple[str, str | None]:
    """Perform one HTTP request to an OpenAI-compatible provider."""

    base_url = str(cfg["base_url"]).rstrip("/")

    url = (
        base_url
        if base_url.endswith("/chat/completions")
        else f"{base_url}/chat/completions"
    )

    headers: dict[str, str] = {
        "Content-Type": "application/json",
    }

    api_key = cfg.get("api_key")

    if api_key and api_key != "not-needed":
        headers["Authorization"] = f"Bearer {api_key}"

    extra_headers = cfg.get("headers")

    if isinstance(extra_headers, dict):
        headers.update(extra_headers)

    payload: dict[str, Any] = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    # -----------------------------------------------------
    # Provider-specific reasoning configuration
    # -----------------------------------------------------

    reasoning_effort = cfg.get("reasoning_effort")

    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    # Disable reasoning for Nemotron Lightning on OpenRouter.
    # This reserves the output-token budget for the actual answer.
    is_openrouter = "openrouter.ai" in base_url.lower()

    model_name = str(cfg.get("model", "")).lower()

    is_nemotron_lightning = (
        model_name.startswith("nvidia/nemotron-3.5-lightning")
    )

    if is_openrouter and is_nemotron_lightning:
        payload["reasoning"] = {
            "effort": "none"
        }

        logger.debug(
            "Disabled reasoning for OpenRouter model %s",
            cfg.get("model"),
        )

    # -----------------------------------------------------
    # Structured output configuration
    # -----------------------------------------------------

    if response_schema is not None and cfg.get(
        "supports_json_schema",
        False,
    ):
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_response",
                "strict": True,
                "schema": response_schema,
            },
        }

    elif json_mode and cfg.get("supports_json_mode", False):
        payload["response_format"] = {
            "type": "json_object",
        }

    timeout = float(
        cfg.get(
            "timeout",
            getattr(settings, "LLM_TIMEOUT_SEC", 60.0),
        )
    )

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=timeout,
    )

    # -----------------------------------------------------
    # JSON schema fallback
    # -----------------------------------------------------

    if (
        response_schema is not None
        and cfg.get("supports_json_schema", False)
        and _is_json_schema_validation_error(response)
    ):
        _log_failed_generation(response)

        if cfg.get("supports_json_mode", False):
            logger.warning(
                "Provider rejected strict JSON Schema output; "
                "retrying with JSON-object mode."
            )

            payload["response_format"] = {
                "type": "json_object",
            }

        else:
            logger.warning(
                "Provider rejected strict JSON Schema output; "
                "retrying without response_format."
            )

            payload.pop("response_format", None)

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout,
        )

    _raise_for_provider_status(response)

    try:
        data = response.json()

    except ValueError as exc:
        raise ValueError(
            "Provider returned an invalid JSON response."
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected provider response to be a dictionary, "
            f"got {type(data).__name__}"
        )

    choices = data.get("choices")

    if not isinstance(choices, list) or not choices:
        raise ValueError(
            f"Provider response contained no choices: {data}"
        )

    choice = choices[0]

    if not isinstance(choice, dict):
        raise ValueError(
            "Provider response contained an invalid choice."
        )

    message = choice.get("message")

    if not isinstance(message, dict):
        raise ValueError(
            f"Provider response contained an invalid message: {choice}"
        )

    finish_reason = choice.get("finish_reason")
    content = message.get("content")

    # -----------------------------------------------------
    # Handle empty content / reasoning-only responses
    # -----------------------------------------------------

    if content is None:

        if (
            return_finish_reason
            and str(finish_reason or "").lower() == "length"
        ):
            logger.warning(
                "Provider returned empty content because the output "
                "limit was reached. Model: %s",
                cfg.get("model"),
            )

            return "", "length"

        # Do not expose internal reasoning as the final answer.
        reasoning = message.get("reasoning")

        if reasoning:
            logger.warning(
                "Provider returned reasoning but no final content. "
                "Model: %s, finish_reason: %s",
                cfg.get("model"),
                finish_reason,
            )

        raise ValueError(
            "Provider response contained no content. "
            f"Model: {cfg.get('model')}, "
            f"finish_reason: {finish_reason}"
        )

    if not isinstance(content, str):
        raise ValueError(
            f"Expected string response content, "
            f"got {type(content).__name__}"
        )

    if return_finish_reason:
        return (
            content,
            str(finish_reason) if finish_reason is not None else None,
        )

    return content


# ---------------------------------------------------------
# JSON SCHEMA ERROR DETECTION
# ---------------------------------------------------------

def _is_json_schema_validation_error(
    response: requests.Response,
) -> bool:
    """Return whether a 400 response indicates generated JSON failed schema validation."""

    if response.status_code != 400:
        return False

    try:
        body = response.json()

    except ValueError:
        return False

    error = body.get("error") if isinstance(body, dict) else None

    if not isinstance(error, dict):
        return False

    message = error.get("message")
    code = error.get("code")

    return (
        isinstance(message, str)
        and "failed to validate json" in message.lower()
    ) or code == "json_validate_failed"


def _log_failed_generation(
    response: requests.Response,
) -> None:
    """Log the model output the provider rejected (Groq's failed_generation)."""

    try:
        body = response.json()

    except ValueError:
        return

    error = body.get("error") if isinstance(body, dict) else None

    failed = (
        error.get("failed_generation")
        if isinstance(error, dict)
        else None
    )

    if failed:
        text = str(failed)

        logger.warning(
            "Provider failed_generation (%d chars; first/last 600 shown): "
            "%s ... %s",
            len(text),
            text[:600],
            text[-600:],
        )


# ---------------------------------------------------------
# PROVIDER ERROR HANDLING
# ---------------------------------------------------------

def _raise_for_provider_status(
    response: requests.Response,
) -> None:
    """Raise HTTP errors with a concise provider message when one is available."""

    try:
        response.raise_for_status()

    except requests.HTTPError as exc:

        try:
            body = response.json()

        except ValueError:
            body = None

        if response.status_code == 400:
            _log_failed_generation(response)

        error = body.get("error") if isinstance(body, dict) else None

        if isinstance(error, dict):
            detail = error.get("message")

        elif isinstance(error, str):
            detail = error

        elif isinstance(body, dict):
            detail = body.get("message")

        else:
            detail = response.text

        if isinstance(detail, str) and detail.strip():

            detail = re.sub(
                r"(?i)(api[_ -]?key\s*[:=]\s*)[^\s,;\"']+",
                r"\1[REDACTED]",
                detail,
            )

            detail = re.sub(
                r"(?i)\b(?:bearer\s+)?"
                r"(?:AIza[0-9A-Za-z_-]{20,}|"
                r"gsk_[A-Za-z0-9]{20,}|"
                r"sk-or-v1-[A-Za-z0-9]{20,})\b",
                "[REDACTED]",
                detail,
            )

            detail = " ".join(detail.split())[:500]

            raise requests.HTTPError(
                f"{exc} — {detail}",
                response=response,
            ) from exc

        raise


# ---------------------------------------------------------
# EMBEDDING MODEL LOADER
# ---------------------------------------------------------

def _get_embedder() -> Any:
    """Return the cached SentenceTransformer instance."""

    global _EMBEDDER, _EMBEDDER_MODEL_NAME

    model_name = llm_config.get_embedding_model_name()

    if (
        _EMBEDDER is not None
        and _EMBEDDER_MODEL_NAME == model_name
    ):
        return _EMBEDDER

    with _EMBEDDER_LOCK:

        if (
            _EMBEDDER is not None
            and _EMBEDDER_MODEL_NAME == model_name
        ):
            return _EMBEDDER

        from sentence_transformers import SentenceTransformer

        device = getattr(
            settings,
            "LLM_EMBED_DEVICE",
            None,
        )

        if device:
            model = SentenceTransformer(
                model_name,
                device=device,
            )

        else:
            model = SentenceTransformer(model_name)

        _EMBEDDER = model
        _EMBEDDER_MODEL_NAME = model_name

        return _EMBEDDER


# ---------------------------------------------------------
# JSON SCHEMA HELPERS
# ---------------------------------------------------------

def _inject_schema_hint(
    messages: list[dict[str, str]],
    schema_hint: str,
) -> list[dict[str, str]]:
    """Append schema instructions to the system message."""

    updated = [dict(m) for m in messages]

    if not schema_hint:
        return updated

    hint_block = (
        "\n\nExpected JSON schema:\n"
        f"{schema_hint}"
    )

    for msg in updated:

        if msg.get("role") == "system":
            msg["content"] = (
                f"{msg.get('content', '')}{hint_block}"
            )

            return updated

    return [
        {
            "role": "system",
            "content": f"Return valid JSON.{hint_block}",
        },
        *updated,
    ]


def _strip_markdown_fences(
    text: str,
) -> str:
    """Remove markdown JSON fences if present."""

    stripped = text.strip()

    match = re.fullmatch(
        r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```",
        stripped,
        flags=re.DOTALL,
    )

    if match:
        return match.group(1).strip()

    return stripped


# ---------------------------------------------------------
# RETRY-AFTER HELPERS
# ---------------------------------------------------------

def _extract_retry_after(
    exc: Exception,
) -> float | None:
    """Extract Retry-After as seconds or an HTTP date."""

    response = getattr(exc, "response", None)

    if response is None:
        return None

    headers = getattr(response, "headers", None)

    if not headers:
        return None

    header = headers.get("Retry-After")

    if not header:
        return None

    header = header.strip()

    try:
        return max(0.0, float(header))

    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(header)

        return max(
            0.0,
            dt.timestamp() - time.time(),
        )

    except (TypeError, ValueError, OverflowError):
        return None


# ---------------------------------------------------------
# RETRYABLE ERROR DETECTION
# ---------------------------------------------------------

def _is_retryable_error(
    exc: Exception,
    retry_after: float | None,
) -> bool:
    """Determine whether an exception should be retried."""

    if isinstance(exc, requests.HTTPError):

        response = getattr(
            exc,
            "response",
            None,
        )

        status = getattr(
            response,
            "status_code",
            None,
        )

        return (
            status in _RETRYABLE_STATUS_CODES
            or status == 408
            or retry_after is not None
        )

    return isinstance(
        exc,
        (
            requests.ConnectionError,
            requests.Timeout,
            ConnectionError,
            TimeoutError,
        ),
    )
