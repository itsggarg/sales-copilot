"""Output guardrails: fact-grounding, hallucination filter, access policy.

run_output_guardrails() order: access policy -> external-action capability check -> number/date
check (deterministic) -> LLM grounding check (optional).

Optional settings (read at call time, defaults in brackets):
    ENABLE_GROUNDING_CHECK      [True]   one extra guardrail_llm call per query; set False to save quota
    HALLUCINATION_FILTER_MODE   ["warn"] "warn" tags flagged sentences, "remove" deletes them
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

import settings
from src.llm.client import chat
from src.query.prompt_builder import NOT_FOUND_MESSAGE, build_prompt, format_sources
from src.query.input_guardrails import describe_entity
from schemas import GuardrailResult, RetrievedContext, User
from src.storage import knowledge_graph
from src.utils.logger import get_logger

logger = get_logger(__name__)

ACTION_LIMITATION_MESSAGE = (
    "I can't send emails, schedule meetings, or update records. "
    "I can help draft a message or outline the steps for you to take."
)
_EXTERNAL_ACTION_VERBS = (
    r"(?:send|sent|sending|email(?:ed|ing)?|schedule(?:d|s|ing)?|"
    r"book(?:ed|s|ing)?|update(?:d|s|ing)?|modify|modified|modifying|"
    r"edit(?:ed|s|ing)?|delete(?:d|s|ing)?|submit(?:ted|s|ting)?|"
    r"contact(?:ed|s|ing)?|invite(?:d|s|ing)?|set up|arrange(?:d|s|ing)?)"
)
_EXTERNAL_ACTION_CLAIM_RE = re.compile(
    rf"\b(?:I|we)\s+(?:(?:can|could|will|would|shall|may|have|has|"
    rf"just|already|am|are|am going to|are going to|did|should|must)\s+){{0,3}}"
    rf"{_EXTERNAL_ACTION_VERBS}\b",
    re.IGNORECASE,
)
_EXTERNAL_ACTION_HELP_RE = re.compile(
    rf"\b(?:I|we)\s+(?:can|could|will|would|may)\s+"
    rf"(?:help|assist)\s+(?:you\s+)?(?:to\s+)?{_EXTERNAL_ACTION_VERBS}\b",
    re.IGNORECASE,
)

ACCESS_DENIED_MESSAGE = ("I can't share that answer because it involves accounts "
                         "you don't have access to.")
NOTHING_VERIFIED_MESSAGE = "I could not verify an answer from the available data."
_WARNING_SUFFIX = " [unverified]"
_MAX_CLAIMS = 10
_MAX_CLAIM_CHARS = 300


def _setting(name: str, default: Any) -> Any:
    return getattr(settings, name, default)


def has_unsupported_external_action_claim(answer: str) -> bool:
    normalized = re.sub(r"\b(I|we)['’]ll\b", r"\1 will", answer or "", flags=re.IGNORECASE)
    normalized = re.sub(r"\b(I|we)['’]ve\b", r"\1 have", normalized, flags=re.IGNORECASE)
    return bool(
        _EXTERNAL_ACTION_CLAIM_RE.search(normalized)
        or _EXTERNAL_ACTION_HELP_RE.search(normalized)
    )


# --------------------------------------------------------------------------- #
# Amount and date extraction (used by the deterministic number check)
# --------------------------------------------------------------------------- #

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sept": 9, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_MDY_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_ALT})\b\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?!\d)"
    rf"(?:,?\s+(?P<year>\d{{4}})(?!\d))?", re.IGNORECASE)
_DMY_RE = re.compile(
    rf"(?<!\d)(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>{_MONTH_ALT})\b\.?"
    rf"(?:,?\s+(?P<year>\d{{4}})(?!\d))?", re.IGNORECASE)

_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[,\-–]\s*\d+)*\s*\]")

_AMOUNT_RE = re.compile(
    r"(?<![\w.])(?P<sym>[$€£₹])?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:(?P<suf>[km]|bn|mm)\b|\s(?P<word>million|thousand|billion)\b)?"
    r"(?:\s(?P<cur>usd|eur|gbp|inr|dollars?|euros?))?",
    re.IGNORECASE,
)
_ANY_NUMBER_RE = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<suf>k|m|mm|bn|million|thousand|billion)\b)?",
    re.IGNORECASE,
)
_MULTIPLIERS = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "million": 1e6,
                "bn": 1e9, "billion": 1e9}

# (year or None, month, day)
_Date = tuple[Optional[int], int, int]


def _valid_md(month: int, day: int) -> bool:
    return 1 <= month <= 12 and 1 <= day <= 31


def _extract_dates(text: str) -> tuple[list[tuple[_Date, str]], str]:
    """Return ([(date, matched_text)], text with the matched dates blanked out)."""
    found: list[tuple[_Date, str]] = []
    spans: list[tuple[int, int]] = []

    def free(span: tuple[int, int]) -> bool:
        return not any(span[0] < e and s < span[1] for s, e in spans)

    for m in _ISO_DATE_RE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_md(mo, d) and free(m.span()):
            found.append(((y, mo, d), m.group(0)))
            spans.append(m.span())
    for regex in (_MDY_RE, _DMY_RE):
        for m in regex.finditer(text):
            mo, d = _MONTHS[m.group("mon").lower()], int(m.group("day"))
            year = int(m.group("year")) if m.group("year") else None
            if _valid_md(mo, d) and free(m.span()):
                found.append(((year, mo, d), m.group(0).strip()))
                spans.append(m.span())

    masked = list(text)
    for s, e in spans:
        masked[s:e] = " " * (e - s)
    return found, "".join(masked)


def _extract_amounts(text: str) -> list[tuple[str, float, float]]:
    """Money-like numbers only: [(matched_text, value, tolerance)].

    A number counts as an amount when it has a currency symbol or code, a k/m/million style
    suffix, or thousands separators. Plain numbers (counts, ids, years) are ignored.
    Tolerance reflects rounding: "$1.2M" allows +-0.05M, "$500,000" allows +-0.5."""
    out: list[tuple[str, float, float]] = []
    for m in _AMOUNT_RE.finditer(text):
        num = m.group("num")
        suffix = (m.group("suf") or m.group("word") or "").lower()
        marked = bool(m.group("sym") or m.group("cur") or suffix or "," in num)
        if not marked:
            continue
        mult = _MULTIPLIERS.get(suffix, 1.0)
        decimals = len(num.split(".")[1]) if "." in num else 0
        value = float(num.replace(",", "")) * mult
        tol = max(0.5, 0.5 * (10 ** -decimals) * mult)
        out.append((m.group(0).strip(), value, tol))
    return out


def _numbers_in(text: str) -> list[float]:
    """Every number in a text (lenient: used only to build the 'supported' set)."""
    vals = []
    for m in _ANY_NUMBER_RE.finditer(text):
        mult = _MULTIPLIERS.get((m.group("suf") or "").lower(), 1.0)
        vals.append(float(m.group("num").replace(",", "")) * mult)
    return vals


def _context_facts(context: RetrievedContext) -> tuple[list[float], list[_Date]]:
    """Numbers and dates from structured rows, memory, communications, and graph facts."""
    numbers: list[float] = []
    dates: list[_Date] = []

    def add_text(text: str) -> None:
        found, _ = _extract_dates(text)
        dates.extend(d for d, _ in found)
        numbers.extend(_numbers_in(text))

    for row in context.sql_rows:
        for key, value in row.items():
            if key == "row_type" or value is None or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                numbers.append(float(value))
            else:
                add_text(str(value))
    for chunk in context.chunks:
        add_text(chunk.text or "")
        if chunk.timestamp:
            add_text(str(chunk.timestamp))
    for fact in context.graph_facts:
        add_text(fact)
    for insight in context.memory_insights:
        for key in ("subject", "predicate", "value", "evidence", "occurred_at"):
            if insight.get(key):
                add_text(str(insight[key]))
    if context.conversation_summary:
        add_text(context.conversation_summary)
    return numbers, dates


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #

def _parse_claims(raw: str) -> list[str]:
    """Pull a list of claim strings out of an LLM reply (object with a list, or a bare list)."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        raise ValueError("no JSON found")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    if isinstance(data, dict):
        data = next((data[k] for k in ("unsupported_claims", "claims", "unsupported") if k in data), None)
    if not isinstance(data, list):
        raise ValueError("JSON has no claim list")
    claims = []
    for item in data:
        if isinstance(item, dict):
            item = item.get("claim") or item.get("text") or ""
        item = " ".join(str(item).split())
        if item:
            claims.append(item[:_MAX_CLAIM_CHARS])
    return claims[:_MAX_CLAIMS]


def _context_text(context: RetrievedContext) -> str:
    """The context exactly as the answer LLM saw it, so [n] citations line up."""
    body = build_prompt("", context)[1]["content"]
    body = body.split("\n\n### Question")[0]
    return body.replace("Answer the question using only the numbered context below.", "").strip()


def check_fact_grounding(
    answer: str,
    context: RetrievedContext,
    allow_general_recommendations: bool = False,
) -> GuardrailResult:
    """Ask guardrail_llm to list claims in `answer` not supported by the context (JSON list).
    passed=True when the list is empty; flags = the unsupported claims.

    If the LLM call or its JSON fails, the check is skipped: passed=True, flags empty, and
    `reason` says why, so a quota error never blocks an answer."""
    system_content = (
            "You are a strict fact-checker. You compare an ANSWER against a CONTEXT. "
            "A claim is unsupported if the CONTEXT does not state it or contradicts it. "
            "Paraphrases of supported facts are fine. Ignore citation markers like [2], and ignore "
            "sentences that only say information could not be found. "
            "Reply with JSON only, in this shape: {\"unsupported_claims\": [\"...\"]}. "
            "Each item must be copied word for word from the ANSWER (a short sentence or phrase). "
            "Use an empty list if every claim is supported."
    )
    if allow_general_recommendations:
        system_content += (
            " Clearly labeled general recommendations are advice, not claims about what happened; "
            "do not flag them merely because they are not stated in the context. Still flag any "
            "unsupported account-specific or historical claim, guarantee, statistic, or invented detail. "
            "Do not flag a concise optional follow-up question unless it asserts an unsupported fact."
        )
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": f"CONTEXT:\n{_context_text(context)}\n\nANSWER:\n{answer}"},
    ]
    try:
        claims = _parse_claims(chat("guardrail_llm", messages, temperature=0, json_mode=True))
    except Exception as exc:  # network, quota, bad JSON: never block the answer on this
        logger.warning("Grounding check skipped: %s", exc)
        return GuardrailResult(passed=True, reason=f"grounding check skipped ({type(exc).__name__})",
                               sanitized_text=answer)
    return GuardrailResult(passed=not claims,
                           reason="" if not claims else f"{len(claims)} unsupported claim(s)",
                           sanitized_text=answer, flags=claims)


def check_numbers_against_sql(answer: str, context: RetrievedContext) -> GuardrailResult:
    """Extract amounts/dates and verify they appear in the retrieved context.
    Cheap, deterministic hallucination check; flags the missing values.

    Amounts match with rounding tolerance ("$350k" matches 350000). A date without a year
    matches on month and day. Flags are the values as written in the answer (e.g. "$900k")."""
    cleaned = _CITATION_RE.sub(" ", answer or "")
    answer_dates, masked = _extract_dates(cleaned)
    answer_amounts = _extract_amounts(masked)
    known_numbers, known_dates = _context_facts(context)

    missing: list[str] = []
    for raw, value, tol in answer_amounts:
        if not any(abs(value - n) <= tol + 1e-9 for n in known_numbers):
            missing.append(raw)
    for (year, month, day), raw in answer_dates:
        ok = any(m == month and d == day and (year is None or y is None or y == year)
                 for y, m, d in known_dates)
        if not ok:
            missing.append(raw)

    missing = list(dict.fromkeys(missing))
    return GuardrailResult(passed=not missing,
                           reason="" if not missing else "values not found in the retrieved data",
                           sanitized_text=answer, flags=missing)


def _is_flagged(sentence: str, flags: list[str]) -> bool:
    norm = " ".join(sentence.lower().split())
    words = set(re.findall(r"\w+", norm))
    for flag in flags:
        nflag = " ".join(flag.lower().split())
        if nflag and nflag in norm:
            return True
        fwords = set(re.findall(r"\w+", nflag))
        # Fallback for claims the LLM slightly reworded: most of the claim's words are in the sentence.
        if len(fwords) >= 4 and len(fwords & words) / len(fwords) >= 0.8:
            return True
    return False


def filter_hallucinations(answer: str, flags: list[str]) -> str:
    """Remove (or append a warning for) sentences containing flagged claims. Returns the filtered answer.

    Mode comes from settings.HALLUCINATION_FILTER_MODE: "warn" (default) appends "[unverified]"
    to each flagged sentence; "remove" deletes it. If removal leaves nothing, a short
    "could not verify" message is returned instead of an empty string."""
    flags = [f.strip() for f in (flags or []) if f and f.strip()]
    if not flags or not answer:
        return answer
    remove = str(_setting("HALLUCINATION_FILTER_MODE", "warn")).lower() == "remove"

    lines_out: list[str] = []
    for line in answer.split("\n"):
        if not line.strip():
            lines_out.append(line)
            continue
        indent = line[: len(line) - len(line.lstrip())]
        kept: list[str] = []
        for sentence in re.split(r"(?<=[.!?])\s+", line.strip()):
            if _is_flagged(sentence, flags):
                if remove:
                    continue
                sentence = sentence.rstrip() + _WARNING_SUFFIX
            kept.append(sentence)
        text = " ".join(kept).strip()
        if remove and (not text or not re.search(r"\w", text)):
            continue  # the whole line (or bare bullet marker) was removed
        lines_out.append(indent + text)

    result = re.sub(r"\n{3,}", "\n\n", "\n".join(lines_out)).strip()
    if remove and not re.search(r"\w", result):
        return NOTHING_VERIFIED_MESSAGE
    return result


_ID_RE = re.compile(r"\b(?:ACC|DL|CON)-\d+\b")


def _blocked_accounts(answer: str, allowed: set[str]) -> set[str]:
    """Account ids mentioned in `answer` (by name or id, via the graph) that are not in `allowed`.

    Ownership comes from input_guardrails.describe_entity (graph edges), the same logic the input
    check uses. A name shared by several accounts (e.g. every account has an "Enterprise Q4" opportunity)
    resolves to several entities; if the user may see at least one of them, the denied twins are
    ignored, as in the input check. Explicit ids (OPP-005) are never given that exemption."""
    explicit = set(_ID_RE.findall(answer))
    candidates = list(dict.fromkeys([*knowledge_graph.find_entities_in_text(answer), *sorted(explicit)]))

    described: list[tuple[str, str, set[str], bool]] = []
    for eid in candidates:
        if eid.startswith(("INT:", "EXT:")):
            continue
        _cid, etype, name, owners = describe_entity(eid)
        if etype:  # empty type = id not in the graph
            described.append((etype, name.lower(), owners, eid in explicit))

    visible_names = {(t, n) for t, n, owners, _x in described if owners and owners <= allowed}
    blocked: set[str] = set()
    for etype, name, owners, is_explicit in described:
        if owners and not owners <= allowed and (is_explicit or (etype, name) not in visible_names):
            blocked |= owners - allowed
    return blocked


def check_access_policy(answer: str, user: User) -> GuardrailResult:
    """Ensure the answer mentions no account the user is not allowed to see (names found via the graph).

    Looks for account, opportunity and contact names and for explicit ACC-/OPP-/CON- ids, and maps each to
    its account through the graph edges. If the graph cannot be read, the check fails closed for restricted users.
    The result never names the blocked accounts, since it may be shown to the user."""
    allowed = {str(a) for a in (user.allowed_account_ids or [])}
    if "*" in allowed:
        return GuardrailResult(passed=True, sanitized_text=answer)
    try:
        blocked = _blocked_accounts(answer or "", allowed)
    except Exception:
        logger.exception("Access check could not run")
        return GuardrailResult(passed=False, reason="access check unavailable",
                               flags=["access_policy: could not verify access"])
    if blocked:
        logger.warning("Access policy blocked an answer for user %s (accounts: %s)",
                       user.user_id, ", ".join(sorted(blocked)))
        return GuardrailResult(passed=False, reason="answer references accounts outside the user's access",
                               flags=["access_policy: answer referenced accounts outside your access"])
    return GuardrailResult(passed=True, sanitized_text=answer)


def _invalid_citations(answer: str, n_sources: int) -> list[str]:
    cited: set[int] = set()
    for m in re.finditer(r"\[([\d,\s]+)\]", answer):
        cited.update(int(x) for x in re.findall(r"\d+", m.group(1)))
    return [f"[{n}]" for n in sorted(cited) if n < 1 or n > n_sources]


def run_output_guardrails(
    answer: str,
    context: RetrievedContext,
    user: User,
    allow_general_recommendations: bool = False,
) -> tuple[str, list[str]]:
    """Run access, capability, grounding and number checks. Returns (final_answer, flags).
    On an access-policy failure the final answer is a refusal message."""
    answer = (answer or "").strip()
    if not answer:
        return NOT_FOUND_MESSAGE, ["empty_answer"]

    access = check_access_policy(answer, user)
    if not access.passed:
        return ACCESS_DENIED_MESSAGE, list(access.flags)

    if has_unsupported_external_action_claim(answer):
        logger.warning("Answer claimed an unsupported external action")
        return ACTION_LIMITATION_MESSAGE, ["unsupported_external_action_claim"]

    flags: list[str] = []
    claims: list[str] = []

    numbers = check_numbers_against_sql(answer, context)
    claims.extend(numbers.flags)
    flags.extend(f"unsupported_value: {v}" for v in numbers.flags)

    if answer != NOT_FOUND_MESSAGE and _setting("ENABLE_GROUNDING_CHECK", True):
        grounding = check_fact_grounding(
            answer,
            context,
            allow_general_recommendations=allow_general_recommendations,
        )
        claims.extend(grounding.flags)
        flags.extend(f"unsupported_claim: {c}" for c in grounding.flags)
        if grounding.reason.startswith("grounding check skipped"):
            flags.append(grounding.reason)

    bad = _invalid_citations(answer, len(format_sources(context)))
    if bad:
        flags.append("invalid_citation: " + ", ".join(bad))

    final = filter_hallucinations(answer, list(dict.fromkeys(claims)))
    return final, flags