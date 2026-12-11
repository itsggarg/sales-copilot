"""Intent classifier and router: decides SQL vs vector vs hybrid and builds the QueryPlan.

Division of labour
------------------
* Route (structured / unstructured / hybrid): one cheap LLM call (intent_classifier role).
  Any failure or invalid label falls back to "hybrid", the safe route that uses both stores.
* Everything else (entities, accounts, opportunities, time range, sub-queries, sql_hint): rules and the graph,
  so no extra LLM calls and no free-tier quota spent.
* Scoping: a user without "*" access never gets an unscoped plan. Entities outside their accounts are
  dropped, and with no usable entity the plan is scoped to their allowed accounts.

Time ranges are ISO dates (YYYY-MM-DD) and BOTH ends are inclusive.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta

import settings
from src.llm.client import chat_json
from src.query.input_guardrails import describe_entity
from schemas import QueryPlan, User
from src.storage import knowledge_graph
from src.utils.logger import get_logger

logger = get_logger(__name__)

_ROUTES = tuple(getattr(settings, "ROUTES", ("structured", "unstructured", "hybrid")))
_ROUTE_ALIASES = {"sql": "structured", "vector": "unstructured", "both": "hybrid", "mixed": "hybrid"}


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You route questions about a sales CRM, customer emails and meeting transcripts.

Choose exactly one route:
- structured: the answer is in CRM fields: amounts, stages, dates, owners, counts, lists of opportunities.
- unstructured: the answer is in what people wrote or said (emails, meeting transcripts): objections, concerns, quotes, summaries of a conversation.
- hybrid: needs both CRM facts and what was said, typically "why" questions about an opportunity outcome, or a question that mixes a fact with a reason.

Examples:
Q: What is the amount of the Figma opportunity? -> structured
Q: List all Closed Lost opportunities this quarter -> structured
Q: When is the expected close date for the Northwind opportunity? -> structured
Q: How many opportunities does Allied Corp have in Negotiation? -> structured
Q: What objections did John raise? -> unstructured
Q: What did Marcus say about SAP? -> unstructured
Q: Summarize the last meeting with Northwind -> unstructured
Q: What security concerns did the customer mention? -> unstructured
Q: Why did the Figma opportunity fail? -> hybrid
Q: How much was the Figma opportunity and why was it lost? -> hybrid
Q: What is the status of the Northwind opportunity and what is blocking it? -> hybrid

Reply with JSON only: {"route": "structured" | "unstructured" | "hybrid"}"""

_SCHEMA_HINT = '{"route": "structured" | "unstructured" | "hybrid"}'


def _normalize_route(value: object) -> str | None:
    route = str(value or "").strip().lower()
    route = _ROUTE_ALIASES.get(route, route)
    return route if route in _ROUTES else None


def classify_intent(query: str, entity_ids: list[str]) -> str:
    """Use chat_json(role="intent_classifier") to return "structured", "unstructured" or "hybrid".

    structured = numbers/stages/dates/lists; unstructured = what was said / why-style from text;
    hybrid = needs both (e.g. "why did the opportunity fail"). Falls back to "hybrid" if the LLM fails
    or returns an invalid route.
    """
    entities = ", ".join(entity_ids) if entity_ids else "none"
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"Q: {query}\n(entities recognised in the question: {entities})"},
    ]
    try:
        result = chat_json("intent_classifier", messages, schema_hint=_SCHEMA_HINT)
        route = _normalize_route(result.get("route") if isinstance(result, dict) else None)
        if route:
            return route
        logger.warning("intent_classifier returned an invalid route (%r); using hybrid", result)
    except Exception as exc:  # rate limit, bad JSON, no API key, network ...
        logger.warning("intent classification failed (%s: %s); using hybrid", type(exc).__name__, exc)
    return "hybrid"


# ---------------------------------------------------------------------------
# Time ranges
# ---------------------------------------------------------------------------

_MONTHS = {
    name: i
    for i, names in enumerate(
        [
            ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
            ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
            ("september", "sept", "sep"), ("october", "oct"), ("november", "nov"), ("december", "dec"),
        ],
        start=1,
    )
    for name in names
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_OFFSETS = {"this": 0, "current": 0, "last": -1, "previous": -1, "past": -1, "next": 1}


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    idx = year * 12 + (month - 1) + delta
    return idx // 12, idx % 12 + 1


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _quarter_bounds(year: int, quarter: int) -> tuple[date, date]:
    first_month = (quarter - 1) * 3 + 1
    start, _ = _month_bounds(year, first_month)
    _, end = _month_bounds(year, first_month + 2)
    return start, end


def _relative_period(unit: str, offset: int, today: date) -> tuple[date, date]:
    if unit == "week":
        start = today - timedelta(days=today.weekday()) + timedelta(weeks=offset)
        return start, start + timedelta(days=6)
    if unit == "month":
        y, m = _add_months(today.year, today.month, offset)
        return _month_bounds(y, m)
    if unit == "quarter":
        idx = today.year * 4 + (today.month - 1) // 3 + offset
        return _quarter_bounds(idx // 4, idx % 4 + 1)
    year = today.year + offset
    return date(year, 1, 1), date(year, 12, 31)


def _rolling_start(today: date, n: int, unit: str) -> date:
    if unit == "day":
        return today - timedelta(days=n)
    if unit == "week":
        return today - timedelta(weeks=n)
    months = n * (12 if unit == "year" else 1)
    y, m = _add_months(today.year, today.month, -months)
    return date(y, m, min(today.day, calendar.monthrange(y, m)[1]))


def _most_recent_year(month: int, today: date) -> int:
    """'in September' with no year means the latest such month that has started (not one in the future)."""
    return today.year if month <= today.month else today.year - 1


def extract_time_range(query: str, today: date | None = None) -> tuple[str, str] | None:
    """Parse phrases like "this quarter", "last month", "in September" into (start_iso, end_iso).
    Rule-based (stdlib only) and relative to today's date. Returns None if no time phrase is present.

    Handles: today / yesterday, this|last|next week|month|quarter|year, last|past N days|weeks|months|years,
    year to date, "in Q3" / "Q3 2025", "in <month> [year]", "<month> <year>", "in <year>".
    A bare month name only counts after in/during/for/of (so the verb "may" is not read as May), and a
    quarter needs a preposition or a year (so the opportunity name "Enterprise Q4" is not read as a date).
    If several phrases appear, the first rule in the order above wins.
    """
    today = today or date.today()
    q = (query or "").lower()

    def fmt(start: date, end: date) -> tuple[str, str]:
        return start.isoformat(), end.isoformat()

    if m := re.search(r"\b(?:last|past|previous)\s+(\d{1,3})\s+(day|week|month|year)s?\b", q):
        return fmt(_rolling_start(today, int(m.group(1)), m.group(2)), today)
    if re.search(r"\btoday\b", q):
        return fmt(today, today)
    if re.search(r"\byesterday\b", q):
        return fmt(today - timedelta(days=1), today - timedelta(days=1))
    if re.search(r"\b(?:year[\s-]to[\s-]date|ytd)\b", q):
        return fmt(date(today.year, 1, 1), today)
    if m := re.search(r"\b(this|current|last|previous|past|next)\s+(week|month|quarter|year)\b", q):
        return fmt(*_relative_period(m.group(2), _OFFSETS[m.group(1)], today))
    # A bare "Q4" is often part of an opportunity name ("Enterprise Q4"), so it needs a preposition or a year.
    if m := re.search(
        r"\b(?:(?:in|during|for|of|from|since|by|through|until|before|after)\s+q([1-4])\b(?:[\s,]*(?:of\s+)?(20\d{2}))?"
        r"|q([1-4])[\s,]+(?:of\s+)?(20\d{2})\b)",
        q,
    ):
        quarter = int(m.group(1) or m.group(3))
        year_text = m.group(2) or m.group(4)
        year = int(year_text) if year_text else (
            today.year if quarter <= (today.month - 1) // 3 + 1 else today.year - 1
        )
        return fmt(*_quarter_bounds(year, quarter))
    if m := re.search(rf"\b(?:(?:in|during|for|of)\s+)?({_MONTH_RE})\.?,?\s+(20\d{{2}})\b", q):
        return fmt(*_month_bounds(int(m.group(2)), _MONTHS[m.group(1)]))
    if m := re.search(rf"\b(?:in|during|for|of)\s+({_MONTH_RE})\b", q):
        month = _MONTHS[m.group(1)]
        return fmt(*_month_bounds(_most_recent_year(month, today), month))
    if m := re.search(r"\b(?:in|during|for|of)\s+(20\d{2})\b(?![-/])", q):
        year = int(m.group(1))
        return fmt(date(year, 1, 1), date(year, 12, 31))
    return None


# ---------------------------------------------------------------------------
# Sub-queries and SQL hints
# ---------------------------------------------------------------------------

_SPLIT_RE = re.compile(
    r"\s*(?:;|,?\s+(?:and|also|as well as|plus)\s+)(?=(?:what|why|how|when|who|which|where|did|does|do|is|are|was|were|list|show|give|tell|summari[sz]e)\b)",
    re.IGNORECASE,
)
_HISTORY_REFERENCE_RE = re.compile(
    # Pronouns need anaphoric question/command shapes. A relative pronoun such
    # as "that" in "deals that closed lost" is part of the current question.
    r"^\s*(?:why|how|when|where|who|what)(?:\s+\w+){0,4}\s+"
    r"(?:it|its|they|them|their|those|these)\b"
    r"|^\s*(?:show|list|summari[sz]e|tell me about)\s+(?:it|them|those|these)\b"
    r"|\b(?:this\s+(?:deal|opportunity|account|company|customer|one)|"
    r"(?:same|former|latter)\s+(?:deal|opportunity|account|company|customer|one)|"
    r"(?:last|latest|most recent)\s+(?:deal|opportunity|account|company|customer|meeting|email)|"
    r"what happened next|tell me more|say more|elaborate|go on|continue|anything else|"
    r"(?:what|how) about (?:it|that|them|those|the same))\b"
    r"|^\s*(?:why|then what|what next)\s*[?.!]*$",
    re.IGNORECASE,
)


def query_references_conversation(query: str) -> bool:
    """Whether the current message explicitly depends on prior-turn context."""
    return bool(_HISTORY_REFERENCE_RE.search((query or "").strip()))


def _split_sub_queries(query: str) -> list[str]:
    """Split a compound question ("why did it fail and what did John say?") into parts; [] if it is a single question."""
    parts: list[str] = []
    for sentence in re.split(r"(?<=\?)\s+", (query or "").strip()):
        parts.extend(p.strip(" ?.,") for p in _SPLIT_RE.split(sentence))
    parts = [p for p in parts if len(p.split()) >= 2]
    return parts if len(parts) > 1 else []


def _sql_hint(query: str, has_time_range: bool) -> str | None:
    """Name the canned SQL pattern for common structured questions (retrieval decides how to run it)."""
    q = (query or "").lower()
    suffix = "_in_range" if has_time_range else ""
    if (
        re.search(r"\bclosed[\s-]?won\b", q)
        and re.search(r"\bclosed[\s-]?lost\b", q)
    ):
        return "closed_outcome_comparison"
    if re.search(r"\bclosed[\s-]?lost\b|\blost opportunities?\b|\bopportunities? (?:we |that were |which were )?lost\b", q):
        return f"closed_lost{suffix}"
    if re.search(r"\bclosed[\s-]?won\b|\bwon opportunities?\b|\bopportunities? (?:we |that were |which were )?won\b", q):
        return f"closed_won{suffix}"
    if re.search(r"\bwhy\b.*\b(?:fail(?:ed)?|lost|lose|won|win|stall(?:ed)?|slip(?:ped)?)\b", q):
        return "opportunity_outcome"
    if re.search(r"\b(?:timeline|history|stage changes?|when did .{0,40}(?:move|change|close))\b", q):
        return "opportunity_timeline"
    if re.search(r"\b(?:how much|amount|worth|value|opportunity size)\b", q):
        return "opportunity_amount"
    if re.search(r"\b(?:stage|status)\b", q):
        return "opportunity_stage"
    if re.search(r"\b(?:open|active) (?:opportunities|pipeline)\b|\bpipeline\b", q):
        return "open_pipeline"
    if re.search(r"\b(?:all|list|show)\b.*\bopportunities?\b", q):
        return "opportunities_for_account"
    return None


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def build_query_plan(
    query: str,
    user: User,
    conversation_summary: str = "",
) -> QueryPlan:
    """Assemble the QueryPlan: entity_ids from knowledge_graph.find_entities_in_text, account_ids /
    opportunity_ids via get_related_ids, time_range, route from classify_intent, sub_queries (split compound
    questions), and a sql_hint for common structured patterns. Conversation history may resolve explicit
    references, but independent questions use only the current query. If the
    user is a rep and no entity is found, scope account_ids to user.allowed_account_ids.

    Scoping rules (anyone without "*" access):
      * an entity whose account is not in allowed_account_ids is dropped (this removes the denied "twins" of a
        opportunity name shared across accounts, which the input guardrail lets through on purpose);
      * if no entity is left, account_ids = the user's allowed accounts, so retrieval is never unscoped.

    opportunity_ids: opportunities named in the query; for an account named without an opportunity, all that account's opportunities
    (SQL can use them directly; vector search should filter on account_ids, since emails can be linked to
    an account but not to an opportunity).
    """
    allowed = set(user.allowed_account_ids or [])
    unrestricted = "*" in allowed
    time_range = extract_time_range(query)
    sql_hint = _sql_hint(query, time_range is not None)
    comparison_request = sql_hint == "closed_outcome_comparison"
    effective_summary = (
        conversation_summary if query_references_conversation(query) else ""
    )

    entity_ids: list[str] = []
    account_ids: list[str] = []
    named_opportunities: list[str] = []
    named_accounts: list[str] = []
    entity_search_text = f"{effective_summary}\n{query}" if effective_summary else query
    for found in knowledge_graph.find_entities_in_text(entity_search_text):
        canonical, etype, _name, owners = describe_entity(found)
        if not unrestricted and (not owners or not owners <= allowed):
            continue
        entity_ids.append(canonical)
        account_ids.extend(sorted(owners))
        if etype == "opportunity":
            named_opportunities.append(canonical)
        elif etype == "account":
            named_accounts.append(canonical)

    opportunity_ids = list(named_opportunities)
    accounts_with_named_opportunity = {a for d in named_opportunities for a in describe_entity(d)[3]}
    for account in named_accounts:
        if account not in accounts_with_named_opportunity:
            opportunity_ids.extend(knowledge_graph.get_related_ids(account, "opportunity"))

    if not entity_ids:
        # Never leave the scope empty: retrieval treats [] as "nothing allowed".
        account_ids = ["*"] if unrestricted else sorted(allowed)

    entity_ids = _unique(entity_ids)
    route = "hybrid" if comparison_request else classify_intent(query, entity_ids)

    return QueryPlan(
        query=query,
        route=route,
        entity_ids=entity_ids,
        account_ids=_unique(account_ids),
        opportunity_ids=_unique(opportunity_ids),
        time_range=time_range,
        sub_queries=_split_sub_queries(query),
        sql_hint=sql_hint if route != "unstructured" else None,
        conversation_summary=effective_summary,
    )