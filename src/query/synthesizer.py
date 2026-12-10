"""Context synthesizer and ranker: time-decay, de-duplication, token budget.

Pipeline (see synthesize): decay chunk scores by age -> drop near-duplicate chunks ->
trim to the token budget. Nothing here mutates its input; every function returns new objects.

Budget model: settings.PROMPT_TOKEN_BUDGET is the size of the WHOLE prompt. A fixed reserve
(PROMPT_OVERHEAD_TOKENS) is set aside for the system message, section headings and the question,
and the rest is spent on context in priority order: SQL rows, recent conversation summary,
structured memory, graph facts, then chunks.
SQL rows, structured memory, conversation summary, and graph facts together may use at most
FIXED_CONTEXT_SHARE of the context budget, so
a large CRM result can never crowd out every passage.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from typing import Any, Optional

import settings
from schemas import Chunk, RetrievedContext
from src.utils.logger import get_logger

try:  # rapidfuzz is already a project dependency (entity resolver); difflib is a safe fallback
    from rapidfuzz import fuzz

    def _similarity(a: str, b: str) -> float:
        return float(fuzz.ratio(a, b))
except ImportError:  # pragma: no cover
    from difflib import SequenceMatcher

    def _similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() * 100.0

logger = get_logger(__name__)

# Optional knobs: read from settings when present, otherwise use these defaults.
_DEDUP_THRESHOLD = float(getattr(settings, "DEDUP_SIMILARITY_THRESHOLD", 90))
_PROMPT_OVERHEAD_TOKENS = int(getattr(settings, "PROMPT_OVERHEAD_TOKENS", 450))
_FIXED_CONTEXT_SHARE = float(getattr(settings, "FIXED_CONTEXT_SHARE", 0.6))

# Rough rendering overhead added by prompt_builder (headers, markers, table header lines).
_GROUP_OVERHEAD_TOKENS = 30      # per SQL row group (title line + table header)
_CHUNK_OVERHEAD_TOKENS = 25      # per chunk (numbered header line + blank line)
_ROW_SKIP_KEYS = ("row_type", "source_file")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _parse_ts(value: Any) -> Optional[datetime]:
    """ISO string/date/datetime -> timezone-aware UTC datetime; None if missing or unparseable."""
    if value is None or value == "":
        return None
    try:
        if isinstance(value, datetime):
            dt = value
        else:
            s = str(value).strip()
            if s.endswith(("Z", "z")):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _row_tokens(row: dict[str, Any]) -> int:
    body = " | ".join(str(v) for k, v in row.items()
                      if k not in _ROW_SKIP_KEYS and v is not None and v != "")
    return estimate_tokens(body) + 2


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def apply_time_decay(chunks: list[Chunk], now_iso: str | None = None) -> list[Chunk]:
    """Multiply each chunk.score by 0.5 ** (age_days / settings.TIME_DECAY_HALF_LIFE_DAYS).
    Chunks without a timestamp are left unchanged."""
    half_life = float(getattr(settings, "TIME_DECAY_HALF_LIFE_DAYS", 0) or 0)
    if half_life <= 0 or not chunks:
        return list(chunks)

    now = _parse_ts(now_iso) or datetime.now(timezone.utc)
    out: list[Chunk] = []
    for chunk in chunks:
        ts = _parse_ts(chunk.timestamp)
        if ts is None:
            out.append(chunk)
            continue
        # A timestamp in the future counts as age 0, never as a boost.
        age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
        factor = 0.5 ** (age_days / half_life)
        out.append(dataclasses.replace(chunk, score=round(chunk.score * factor, 6)))
    return out


def deduplicate_context(chunks: list[Chunk]) -> list[Chunk]:
    """Remove chunks whose text is near-identical to a higher-scored chunk (rapidfuzz ratio > 90).

    Returns the survivors ordered by score, highest first."""
    ordered = sorted(chunks, key=lambda c: (-c.score, c.chunk_id))
    kept: list[Chunk] = []
    kept_norm: list[str] = []
    for chunk in ordered:
        norm = _normalize(chunk.text)
        if not norm:
            continue
        if any(_similarity(norm, other) > _DEDUP_THRESHOLD for other in kept_norm):
            continue
        kept.append(chunk)
        kept_norm.append(norm)
    return kept


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: len(text) // 4 (never 0 for non-empty text)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def rank_and_trim(context: RetrievedContext, token_budget: int) -> RetrievedContext:
    """Sort chunks by score, then keep SQL rows and graph facts first and add chunks until the budget is used."""
    available = max(0, token_budget - _PROMPT_OVERHEAD_TOKENS)
    fixed_cap = int(available * _FIXED_CONTEXT_SHARE)
    used = 0

    # 1. SQL rows (authoritative CRM data), in the order retrieval gave them: opportunities first.
    rows: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for row in context.sql_rows:
        group = str(row.get("row_type", ""))
        cost = _row_tokens(row) + (0 if group in seen_groups else _GROUP_OVERHEAD_TOKENS)
        if used + cost > fixed_cap:
            break
        seen_groups.add(group)
        rows.append(row)
        used += cost

    # Keep every alternative in a conflict group together so trimming cannot hide one side.
    memory_groups: dict[str, list[dict[str, Any]]] = {}
    for insight in context.memory_insights:
        key = str(insight.get("memory_key") or insight.get("entry_id") or "")
        memory_groups.setdefault(key, []).append(insight)
    memory_insights: list[dict[str, Any]] = []
    for group in memory_groups.values():
        cost = sum(_row_tokens(row) for row in group) + 10
        if used + cost > fixed_cap:
            continue
        memory_insights.extend(group)
        used += cost

    summary = (context.conversation_summary or "").strip()
    if summary:
        summary_cost = estimate_tokens(summary) + 10
        if used + summary_cost > fixed_cap:
            summary_chars = max(0, (fixed_cap - used - 10) * 4)
            summary = summary[:summary_chars].rsplit(" ", 1)[0]
            summary_cost = estimate_tokens(summary) + 10 if summary else 0
        used += summary_cost

    # 3. Graph facts.
    facts: list[str] = []
    for fact in context.graph_facts:
        cost = estimate_tokens(fact) + 2
        if used + cost > fixed_cap:
            break
        facts.append(fact)
        used += cost

    # 4. Chunks, best score first, until the remaining budget is used. A chunk that does not
    # fit is skipped so a smaller, lower-ranked one still can.
    kept: list[Chunk] = []
    remaining = available - used
    for chunk in sorted(
        context.chunks,
        key=lambda c: (
            not bool((c.metadata or {}).get("diagnostic_for_opportunities")),
            -c.score,
            c.chunk_id,
        ),
    ):
        cost = estimate_tokens(chunk.text) + _CHUNK_OVERHEAD_TOKENS
        if cost > remaining:
            continue
        kept.append(chunk)
        remaining -= cost

    dropped = (
        len(context.sql_rows) - len(rows),
        len(context.memory_insights) - len(memory_insights),
        len(context.graph_facts) - len(facts),
        len(context.chunks) - len(kept),
    )
    if any(dropped):
        logger.info(
            "rank_and_trim: dropped %d sql rows, %d memory insights, %d graph facts, %d chunks to fit budget %d",
                    *dropped, token_budget)
    return RetrievedContext(
        sql_rows=rows,
        chunks=kept,
        graph_facts=facts,
        memory_insights=memory_insights,
        conversation_summary=summary,
    )


def synthesize(context: RetrievedContext) -> RetrievedContext:
    """apply_time_decay -> deduplicate_context -> rank_and_trim(settings.PROMPT_TOKEN_BUDGET)."""
    chunks = deduplicate_context(apply_time_decay(context.chunks))
    facts = list(dict.fromkeys(context.graph_facts))   # drop exact repeats, keep order
    merged = RetrievedContext(
        sql_rows=list(context.sql_rows),
        chunks=chunks,
        graph_facts=facts,
        memory_insights=list(context.memory_insights),
        conversation_summary=context.conversation_summary,
    )
    return rank_and_trim(merged, settings.PROMPT_TOKEN_BUDGET)