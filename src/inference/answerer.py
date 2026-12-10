"""LLM inference."""
from __future__ import annotations

import re

import settings
from schemas import StructuredAnswer
from src.llm.client import chat, chat_json
from src.query.prompt_builder import NOT_FOUND_MESSAGE
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Some free-tier / local reasoning models prepend their chain of thought in <think> tags.
# An unclosed tag (truncated output) is removed to the end of the text.
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_ANSWER_SCHEMA_HINT = (
    '{"answer":"string","status":"answered|insufficient_information",'
    '"follow_up_question":"string|null"}'
)


def _with_output_budget(
    messages: list[dict[str, str]],
    max_tokens: int,
) -> list[dict[str, str]]:
    target_tokens = max(1, int(max_tokens * 0.9))
    instruction = (
        f"Response budget: the hard output limit is {max_tokens} tokens; aim to stay within "
        f"{target_tokens} tokens. Prioritize a complete answer to every requested item, "
        "use concise wording, and avoid repeating tables or summaries."
    )
    budgeted = [dict(message) for message in messages]
    for index, message in enumerate(budgeted):
        if message.get("role") == "system":
            message["content"] = f"{message.get('content', '').rstrip()}\n\n{instruction}"
            break
    else:
        budgeted.insert(0, {"role": "system", "content": instruction})
    return budgeted


def generate_answer(messages: list[dict[str, str]]) -> str:
    """Generate an answer, retrying once with a larger cap if the provider truncates it.

    Reasoning blocks (<think>...</think>) are stripped. An empty reply becomes the standard
    "not found" message so downstream guardrails always get text. Provider errors (after the
    client's own retries) are not caught here; the pipeline decides how to report them."""
    max_tokens = max(1, int(getattr(settings, "ANSWER_MAX_TOKENS", 2500)))
    response = chat(
        "answer_llm",
        _with_output_budget(messages, max_tokens),
        temperature=0.1,
        max_tokens=max_tokens,
        return_finish_reason=True,
    )
    if isinstance(response, tuple):
        raw, finish_reason = response
    else:
        raw, finish_reason = response, None

    retry_max_tokens = max_tokens
    if str(finish_reason or "").lower() == "length":
        retry_max_tokens = max(
            max_tokens,
            int(getattr(settings, "ANSWER_RETRY_MAX_TOKENS", 5000)),
        )
        if retry_max_tokens > max_tokens:
            logger.warning(
                "answer_llm reached the %d-token limit; retrying with %d tokens",
                max_tokens,
                retry_max_tokens,
            )
            response = chat(
                "answer_llm",
                _with_output_budget(messages, retry_max_tokens),
                temperature=0.1,
                max_tokens=retry_max_tokens,
                return_finish_reason=True,
            )
            if isinstance(response, tuple):
                raw, finish_reason = response
            else:
                raw, finish_reason = response, None

    answer = _THINK_RE.sub("", raw or "").strip()
    if not answer:
        logger.warning("answer_llm returned an empty reply; using the not-found message")
        return NOT_FOUND_MESSAGE
    if str(finish_reason or "").lower() == "length":
        logger.warning("answer_llm reached the %d-token retry limit; response may be incomplete", retry_max_tokens)
        answer += (
            "\n\n[This answer may be incomplete because the model reached its output limit. "
            "Try a narrower question.]"
        )
    return answer


def generate_structured_answer(messages: list[dict[str, str]]) -> StructuredAnswer:
    """Generate a JSON answer and reject responses that do not match the answer contract."""
    max_tokens = max(1, int(getattr(settings, "ANSWER_MAX_TOKENS", 2500)))
    retry_max_tokens = max(
        max_tokens,
        int(getattr(settings, "ANSWER_RETRY_MAX_TOKENS", 5000)),
    )
    budgeted = _with_output_budget(messages, max_tokens)
    budgeted[0]["content"] = (
        budgeted[0]["content"].rstrip()
        + "\n\nReturn exactly one JSON object with the required fields. "
        "Put a relevant optional follow-up question in follow_up_question, not in answer. "
        "Use status 'insufficient_information' only when the available evidence cannot answer."
    )

    schema_retries = max(0, int(getattr(settings, "ANSWER_SCHEMA_RETRIES", 1)))
    last_error: ValueError | None = None
    for attempt in range(schema_retries + 1):
        response = chat_json(
            "answer_llm",
            budgeted,
            schema_hint=_ANSWER_SCHEMA_HINT,
            temperature=0.1,
            max_tokens=max_tokens,
            retry_max_tokens=retry_max_tokens,
        )
        answer = response.get("answer")
        status = response.get("status")
        follow_up = response.get("follow_up_question")
        valid = (
            set(response) == {"answer", "status", "follow_up_question"}
            and isinstance(answer, str)
            and bool(answer.strip())
            and isinstance(status, str)
            and status in {"answered", "insufficient_information"}
            and (follow_up is None or isinstance(follow_up, str))
        )
        if valid:
            answer = _THINK_RE.sub("", answer).strip()
            if not answer:
                last_error = ValueError("Structured answer contained no customer-facing text.")
            else:
                question = _THINK_RE.sub("", follow_up or "").strip() or None
                return StructuredAnswer(
                    answer=answer,
                    status=status,
                    follow_up_question=question,
                )
        else:
            last_error = ValueError(
                "Structured answer must contain a non-empty answer, a supported status, "
                "and a string-or-null follow_up_question with no extra fields."
            )
        if attempt < schema_retries:
            budgeted = [dict(message) for message in budgeted]
            budgeted[0]["content"] += (
                f"\nThe previous JSON did not satisfy the required answer schema: {last_error} "
                "Return a corrected JSON object only."
            )

    raise last_error or ValueError("Structured answer generation failed.")