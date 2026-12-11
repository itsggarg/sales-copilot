"""Query orchestration behind `python main.py query` / `chat`."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import time
from typing import Any

import settings
from src.inference.answerer import generate_structured_answer
from src.inference.conversation_summarizer import filter_summary_for_query
from src.inference.output_guardrails import (
    ACCESS_DENIED_MESSAGE,
    ACTION_LIMITATION_MESSAGE,
    run_output_guardrails,
)
from src.query.domain_guardrails import DOMAIN_REJECTION_MESSAGE
from src.query.input_guardrails import load_user, run_input_guardrails
from src.query.intent_router import build_query_plan
from src.query.prompt_builder import (
    build_prompt,
    format_sources,
    is_recommendation_request,
    NOT_FOUND_MESSAGE,
    strip_source_citations,
)
from src.query.retrieval_orchestrator import retrieve
from src.query.synthesizer import rank_and_trim, synthesize
from schemas import AnswerResult, GuardrailResult, RetrievedContext
from src.storage import sql_store, vector_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

_NOT_READY_MESSAGE = ("The data store is empty or incomplete. "
                      "Run `python main.py refresh` first, then ask again.")


# --------------------------------------------------------------------------- #
# Store readiness
# --------------------------------------------------------------------------- #

def ensure_store_ready() -> bool:
    """True if SQL has rows, the vector store has chunks and the graph file exists; else False."""
    problems: list[str] = []

    try:
        rows = sql_store.run_query("SELECT COUNT(*) AS n FROM opportunities")
        if not rows or not rows[0].get("n"):
            problems.append("SQL store has no opportunities")
    except Exception as exc:  # missing table, locked file, ...
        problems.append(f"SQL store unreadable ({exc})")

    if vector_store.count() <= 0:
        problems.append("vector store has no chunks")

    if not Path(settings.GRAPH_PATH).exists():
        problems.append(f"graph file missing ({settings.GRAPH_PATH})")

    if problems:
        logger.warning("Store not ready: %s. Run `python main.py refresh`.", "; ".join(problems))
    return not problems


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

def _blocked_result(guard: GuardrailResult) -> AnswerResult:
    """Build an AnswerResult for a request blocked by the input guardrails (polite refusal + reason as a flag)."""
    reason = (guard.reason or "").strip()
    answer = "Sorry, I can't help with that request."
    if reason:
        answer += f" {reason.rstrip('.')}."
    flags = list(guard.flags or [])
    reason_flag = f"input_guardrail: {reason or 'blocked'}"
    if reason_flag not in flags:
        flags.append(reason_flag)
    return AnswerResult(
        answer=answer,
        sources=[],
        guardrail_flags=flags,
        structured_response={
            "answer": answer,
            "status": "blocked",
            "follow_up_question": None,
        },
    )


def _simple_result(answer: str, flag: str) -> AnswerResult:
    return AnswerResult(
        answer=answer,
        sources=[],
        guardrail_flags=[flag],
        structured_response={
            "answer": answer,
            "status": "blocked" if flag != "empty_query" else "answered",
            "follow_up_question": None,
        },
    )


# --------------------------------------------------------------------------- #
# Debug formatting (everything in result.debug is a readable string)
# --------------------------------------------------------------------------- #

def _fmt_plan(plan: Any) -> str:
    data = dataclasses.asdict(plan) if dataclasses.is_dataclass(plan) else dict(vars(plan))
    return json.dumps(data, indent=2, default=str)


def _fmt_context(ctx: RetrievedContext) -> str:
    lines = []
    if ctx.conversation_summary:
        lines.extend(["recent conversation summary:", ctx.conversation_summary])
    lines.append(f"graph facts ({len(ctx.graph_facts)}):")
    lines += [f"  - {f}" for f in ctx.graph_facts] or ["  (none)"]
    lines.append(f"structured memory ({len(ctx.memory_insights)}):")
    lines += [
        "  - " + ", ".join(
            f"{key}={value}" for key, value in insight.items()
            if key not in {"memory_key", "entry_id"} and value not in (None, "")
        )
        for insight in ctx.memory_insights
    ] or ["  (none)"]
    lines.append(f"sql rows ({len(ctx.sql_rows)}):")
    for row in ctx.sql_rows:
        lines.append("  - " + ", ".join(f"{k}={v}" for k, v in row.items()
                                         if k != "source_file" and v not in (None, "")))
    if not ctx.sql_rows:
        lines.append("  (none)")
    lines.append(f"chunks ({len(ctx.chunks)}):")
    for c in ctx.chunks:
        text = " ".join((c.text or "").split())
        lines.append(f"  - {c.chunk_id} score={c.score:.3f} {c.source_type} "
                     f"{c.source_record_id} account={c.account_id} opportunity={c.opportunity_id}: "
                     f"{text[:160]}{'...' if len(text) > 160 else ''}")
    if not ctx.chunks:
        lines.append("  (none)")
    return "\n".join(lines)


def _fmt_prompt(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def answer_query(
    query: str,
    user_id: str,
    debug: bool = False,
    conversation_summary: str = "",
) -> AnswerResult:
    """Full chain:
    load_user -> run_input_guardrails -> build_query_plan -> retrieve -> synthesize -> build_prompt ->
    generate_answer -> run_output_guardrails -> AnswerResult(answer, sources, flags).
    conversation_summary provides bounded context only when the current query explicitly refers to prior turns.
    If debug, put plan, synthesized context and prompt messages in result.debug (as readable strings).

    Unexpected errors become a short failure message plus a flag, unless debug is on, in which
    case they are raised so the traceback is visible."""
    query = (query or "").strip()
    conversation_summary = (conversation_summary or "").strip()
    if not query:
        return _simple_result("Please enter a question.", "empty_query")

    try:
        user = load_user(user_id)
    except (KeyError, ValueError, FileNotFoundError):
        user = None
    if user is None:
        return _simple_result(f"I don't know the user '{user_id}'.", "unknown_user")

    if not ensure_store_ready():
        return _simple_result(_NOT_READY_MESSAGE, "store_not_ready")

    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    def stage(name: str, started: float) -> None:
        timings[name] = time.perf_counter() - started
        logger.info("query stage %-10s %.2fs", name, timings[name])

    try:
        t = time.perf_counter()
        guard = run_input_guardrails(query, user)
        stage("input_guard", t)
        if not guard.passed:
            result = _blocked_result(guard)
            if debug:
                result.debug = {"input_guardrail": f"blocked: {guard.reason}; flags={guard.flags}"}
            return result
        clean_query = (guard.sanitized_text or query).strip()
        input_flags = [f"pii_masked: {f}" for f in (guard.flags or [])]

        t = time.perf_counter()
        plan = build_query_plan(
            clean_query,
            user,
            conversation_summary=conversation_summary,
        )
        stage("plan", t)

        t = time.perf_counter()
        retrieved = retrieve(plan)
        stage("retrieve", t)

        t = time.perf_counter()
        context = synthesize(retrieved)
        if plan.conversation_summary:
            try:
                context.conversation_summary = filter_summary_for_query(
                    clean_query,
                    plan.conversation_summary,
                    context,
                )
            except Exception as exc:
                logger.warning(
                    "Conversation memory filter skipped (%s): %s",
                    type(exc).__name__,
                    exc,
                )
                context.conversation_summary = ""
            if context.conversation_summary:
                context = rank_and_trim(context, settings.PROMPT_TOKEN_BUDGET)
        messages = build_prompt(clean_query, context)
        sources = format_sources(context)
        stage("prompt", t)

        t = time.perf_counter()
        draft = generate_structured_answer(messages)
        stage("answer", t)

        draft_text = draft.answer
        if draft.follow_up_question:
            draft_text += "\n\n" + draft.follow_up_question
        t = time.perf_counter()
        final_answer, output_flags = run_output_guardrails(
            draft_text,
            context,
            user,
            allow_general_recommendations=is_recommendation_request(clean_query),
        )
        final_answer = strip_source_citations(final_answer)
        follow_up = (
            strip_source_citations(draft.follow_up_question)
            if draft.follow_up_question else None
        )
        if final_answer in {
            ACCESS_DENIED_MESSAGE, ACTION_LIMITATION_MESSAGE, DOMAIN_REJECTION_MESSAGE
        }:
            response_status = "blocked"
            follow_up = None
        elif draft.status == "insufficient_information" or final_answer == NOT_FOUND_MESSAGE:
            response_status = "insufficient_information"
            follow_up = None
        else:
            response_status = "answered"
            if follow_up and follow_up not in final_answer:
                follow_up = None
        stage("out_guard", t)
    except Exception as exc:
        if debug:
            raise
        logger.exception("Query pipeline failed")
        return _simple_result("Sorry, something went wrong while answering. Please try again.",
                              f"pipeline_error: {type(exc).__name__}")

    # A refused answer must not leak the passages it was built from.
    if final_answer in {ACCESS_DENIED_MESSAGE, DOMAIN_REJECTION_MESSAGE}:
        sources = []

    result = AnswerResult(
        answer=final_answer,
        sources=sources,
        guardrail_flags=list(dict.fromkeys(input_flags + output_flags)),
        structured_response={
            "answer": final_answer,
            "status": response_status,
            "follow_up_question": follow_up,
        },
    )
    if debug:
        timings["total"] = time.perf_counter() - t_all
        result.debug = {
            "plan": _fmt_plan(plan),
            "context": _fmt_context(context),
            "prompt": _fmt_prompt(messages),
            "draft_answer": json.dumps(dataclasses.asdict(draft), ensure_ascii=False),
            "timings": ", ".join(f"{k}={v:.2f}s" for k, v in timings.items()),
        }
    return result