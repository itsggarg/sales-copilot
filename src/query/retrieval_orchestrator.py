"""Context retrieval orchestrator: pulls context from SQL, vector DB and graph per the plan.

Access scoping contract (set by intent_router.build_query_plan):
    plan.account_ids is ALWAYS the allowed scope for this query: the named accounts, or the
    user's allowed accounts, or ["*"] for a manager. An empty list means "nothing allowed" and
    every retriever returns nothing (fail closed), matching sql_store and vector_store.
    plan.opportunity_ids narrows SQL within that scope; vector search narrows by opportunity only for opportunities the
    question named (those also in plan.entity_ids). An empty list means "no opportunity narrowing".

Row shapes returned in RetrievedContext.sql_rows carry a "row_type" key:
    "opportunity"           one row of the opportunities table
    "opportunity_timeline"  one row of opportunity_history
    "query_result"   a row from text_to_sql (only when ENABLE_TEXT_TO_SQL is on)
"""
from __future__ import annotations

import re
from typing import Any, Optional

import settings
from schemas import Chunk, QueryPlan, RetrievedContext
from src.query.prompt_builder import is_recommendation_request
from src.storage import knowledge_graph, sql_store, vector_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Optional knobs: read from settings when present, otherwise use these defaults.
_MAX_OPPORTUNITY_ROWS = int(getattr(settings, "RETRIEVAL_MAX_OPPORTUNITY_ROWS", 25))
_MAX_TIMELINE_OPPORTUNITIES = int(getattr(settings, "RETRIEVAL_MAX_TIMELINE_OPPORTUNITIES", 5))
_MAX_GRAPH_FACTS = int(getattr(settings, "RETRIEVAL_MAX_GRAPH_FACTS", 30))
_GRAPH_DEPTH = int(getattr(settings, "RETRIEVAL_GRAPH_DEPTH", 1))
_MAX_CHUNKS = int(getattr(settings, "RETRIEVAL_MAX_CHUNKS", settings.TOP_K_VECTOR * 2))
_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY = int(
    getattr(settings, "RETRIEVAL_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY", 1)
)
_ENABLE_TEXT_TO_SQL = bool(getattr(settings, "ENABLE_TEXT_TO_SQL", False))

# sql_hint (set by the router) -> opportunity stage for the canned filter query.
_HINT_STAGES = {
    "closed_lost": "Closed Lost",
    "closed_lost_in_range": "Closed Lost",
    "closed_won": "Closed Won",
    "closed_won_in_range": "Closed Won",
}
_CANNED_SQL_HINTS = {"closed_outcome_comparison", *_HINT_STAGES}

# Node types worth turning into prompt facts. Emails and meetings are left out because
# their content already arrives through the vector chunks, and listing every one bloats the prompt.
_FACT_NODE_TYPES = ("account", "opportunity", "contact")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _account_scope(plan: QueryPlan) -> Optional[set[str]]:
    """None = all accounts allowed; otherwise the set of allowed account ids (maybe empty)."""
    ids = list(plan.account_ids or [])
    if "*" in ids:
        return None
    return set(ids)


def _day(value: Any) -> Optional[str]:
    """ISO datetime/date -> 'YYYY-MM-DD' (what sql_store compares close_date against)."""
    return str(value)[:10] if value else None


def _tag(rows: list[dict[str, Any]], row_type: str) -> list[dict[str, Any]]:
    return [{"row_type": row_type, **row} for row in rows]


def _unique_queries(plan: QueryPlan) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for q in [plan.query, *(plan.sub_queries or [])]:
        q = (q or "").strip()
        if q and plan.conversation_summary:
            q = f"{q}\n\nRelevant recent conversation: {plan.conversation_summary}"
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out


# --------------------------------------------------------------------------- #
# Structured (SQL)
# --------------------------------------------------------------------------- #

def _fetch_opportunities(plan: QueryPlan) -> list[dict[str, Any]]:
    """Pick the right canned opportunity query for the plan."""
    start, end = (None, None)
    if plan.time_range:
        start, end = (list(plan.time_range) + [None, None])[:2]
        start, end = _day(start), _day(end)

    if plan.sql_hint == "closed_outcome_comparison":
        match = re.search(r"\b(?:last|latest|most recent)\s+(\d{1,2})\b", plan.query, re.IGNORECASE)
        requested = int(match.group(1)) if match else 5
        limit = min(requested, max(1, _MAX_OPPORTUNITY_ROWS // 2))
        opportunities = []
        for stage in ("Closed Won", "Closed Lost"):
            stage_rows = sql_store.get_opportunities_by_filter(
                stage=stage,
                start=start,
                end=end,
                account_ids=plan.account_ids,
            )
            newest = sorted(
                stage_rows,
                key=lambda row: (
                    str(row.get("close_date") or ""),
                    str(row.get("opportunity_id") or ""),
                ),
                reverse=True,
            )
            opportunities.extend(newest[:limit])
        return sorted(
            opportunities,
            key=lambda row: (
                str(row.get("close_date") or ""),
                str(row.get("opportunity_id") or ""),
            ),
            reverse=True,
        )

    stage = _HINT_STAGES.get(plan.sql_hint or "")
    if stage:
        # List-style question, e.g. "all Closed Lost opportunities this quarter".
        return sql_store.get_opportunities_by_filter(
            stage=stage, start=start, end=end, account_ids=plan.account_ids
        )

    if plan.entity_ids or plan.opportunity_ids:
        # Question about a named account/opportunity/contact: all its opportunities, no date filter,
        # because the time range describes the conversation, not the opportunity's close date.
        opportunities = sql_store.get_opportunities_by_filter(account_ids=plan.account_ids)
        if plan.opportunity_ids:
            wanted = set(plan.opportunity_ids)
            opportunities = [d for d in opportunities if d.get("opportunity_id") in wanted]
        return opportunities

    # No named entity: list opportunities inside the user's scope, filtered by date if one was given.
    return sql_store.get_opportunities_by_filter(start=start, end=end, account_ids=plan.account_ids)


def retrieve_structured(plan: QueryPlan) -> list[dict]:
    """Query SQL scoped by plan.account_ids / opportunity_ids / time_range: opportunity rows, opportunity timeline
    (history) and, for list-style questions, sql_store.get_opportunities_by_filter. May fall back to
    text_to_sql when plan.sql_hint is empty."""
    if not plan.account_ids:
        logger.warning("retrieve_structured: empty account scope; returning nothing")
        return []

    opportunities = _fetch_opportunities(plan)

    # Defensive scope check in case a canned query ever returns more than it should.
    scope = _account_scope(plan)
    if scope is not None:
        opportunities = [d for d in opportunities if d.get("account_id") in scope]

    if len(opportunities) > _MAX_OPPORTUNITY_ROWS:
        logger.info("retrieve_structured: trimming %d opportunities to %d", len(opportunities), _MAX_OPPORTUNITY_ROWS)
        opportunities = opportunities[:_MAX_OPPORTUNITY_ROWS]

    rows = _tag(opportunities, "opportunity")

    # Timelines explain how an opportunity moved (stage changes, amount changes). Only worth the
    # tokens when the result set is small.
    if 0 < len(opportunities) <= _MAX_TIMELINE_OPPORTUNITIES:
        for opportunity in opportunities:
            rows.extend(_tag(sql_store.get_opportunity_timeline(opportunity["opportunity_id"]), "opportunity_timeline"))

    # Free-form fallback whenever the hint has no complete canned implementation.
    if (
        _ENABLE_TEXT_TO_SQL
        and plan.route in ("structured", "hybrid")
        and plan.sql_hint not in _CANNED_SQL_HINTS
    ):
        try:
            query_rows = sql_store.text_to_sql(plan.query, list(plan.account_ids))
            if query_rows:
                return _tag(query_rows, "query_result")
        except Exception:
            logger.exception("text_to_sql failed; continuing with canned results")

    return rows


# --------------------------------------------------------------------------- #
# Unstructured (vector)
# --------------------------------------------------------------------------- #

def _search_one(query: str, plan: QueryPlan) -> list[Chunk]:
    # Filter by opportunity only when the question NAMED an opportunity (it is then also in plan.entity_ids).
    # For an account question the router fills opportunity_ids with all of the account's opportunities, but
    # emails can be linked to an account without an opportunity, so those must stay reachable.
    named = set(plan.entity_ids or [])
    opportunity_ids = [d for d in plan.opportunity_ids if d in named] or None
    chunks = vector_store.search(
        query,
        top_k=settings.TOP_K_VECTOR,
        account_ids=plan.account_ids,
        opportunity_ids=opportunity_ids,
        time_range=plan.time_range,
    )
    if not chunks and opportunity_ids:
        # Some chunks are linked to an account but not to a specific opportunity; retry at account level.
        chunks = vector_store.search(
            query,
            top_k=settings.TOP_K_VECTOR,
            account_ids=plan.account_ids,
            opportunity_ids=None,
            time_range=plan.time_range,
        )
    return chunks


def _mark_diagnostic_chunk(chunk: Chunk, opportunity_id: str) -> None:
    metadata = dict(chunk.metadata or {})
    opportunity_ids = list(metadata.get("diagnostic_for_opportunities") or [])
    if opportunity_id not in opportunity_ids:
        opportunity_ids.append(opportunity_id)
    metadata["diagnostic_for_opportunities"] = opportunity_ids
    chunk.metadata = metadata


def _retrieve_opportunity_diagnostics(
    plan: QueryPlan,
    opportunity_rows: list[dict[str, Any]],
    best: dict[str, Chunk],
) -> None:
    """Fetch targeted communications for each in-scope opportunity in a recommendation query."""
    scope = _account_scope(plan)
    for row in opportunity_rows:
        opportunity_id = str(row.get("opportunity_id") or "")
        account_id = str(row.get("account_id") or "")
        if not opportunity_id or not account_id or (scope is not None and account_id not in scope):
            continue

        query = " ".join(
            part for part in (
                plan.query,
                str(row.get("name") or ""),
                str(row.get("loss_reason") or ""),
            ) if part
        )
        matches = vector_store.search(
            query,
            top_k=_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY,
            account_ids=[account_id],
            opportunity_ids=[opportunity_id],
            time_range=None,
        )
        if not matches:
            matches = vector_store.search(
                query,
                top_k=_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY,
                account_ids=[account_id],
                opportunity_ids=None,
                time_range=None,
            )

        for chunk in matches[:_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY]:
            _mark_diagnostic_chunk(chunk, opportunity_id)
            existing = best.get(chunk.chunk_id)
            if existing is None or chunk.score > existing.score:
                if existing is not None:
                    for related_id in (existing.metadata or {}).get("diagnostic_for_opportunities", []):
                        _mark_diagnostic_chunk(chunk, related_id)
                best[chunk.chunk_id] = chunk
            else:
                _mark_diagnostic_chunk(existing, opportunity_id)


def retrieve_unstructured(
    plan: QueryPlan,
    opportunity_rows: Optional[list[dict[str, Any]]] = None,
) -> list:
    """Run vector_store.search for plan.query and each sub_query, filtered by account/opportunity/time.
    For explicit recommendation requests, also fetch targeted passages per opportunity row.
    Merge results, keep the best score per chunk_id. Returns list[Chunk]."""
    if not plan.account_ids:
        logger.warning("retrieve_unstructured: empty account scope; returning nothing")
        return []

    best: dict[str, Chunk] = {}
    for query in _unique_queries(plan):
        for chunk in _search_one(query, plan):
            prev = best.get(chunk.chunk_id)
            if prev is None or chunk.score > prev.score:
                best[chunk.chunk_id] = chunk

    if is_recommendation_request(plan.query) and opportunity_rows:
        _retrieve_opportunity_diagnostics(plan, opportunity_rows, best)

    merged = sorted(
        best.values(),
        key=lambda c: (
            not bool((c.metadata or {}).get("diagnostic_for_opportunities")),
            -c.score,
            c.chunk_id,
        ),
    )
    return merged[:_MAX_CHUNKS]


# --------------------------------------------------------------------------- #
# Graph facts
# --------------------------------------------------------------------------- #

def _node_in_scope(node: dict, scope: Optional[set[str]]) -> bool:
    if scope is None:
        return True
    ntype = node.get("type")
    attrs = node.get("attributes") or {}
    if ntype == "account":
        return node.get("entity_id") in scope
    if ntype in ("opportunity", "contact"):
        account_id = attrs.get("account_id")
        # Contacts that are not in the CRM have no account_id; they are only ever
        # reached through an entity that is itself in scope.
        return account_id in scope if account_id else ntype == "contact"
    return False


def _relationship_conflict_insights(plan: QueryPlan) -> list[dict[str, Any]]:
    query = " ".join([plan.query, *(plan.sub_queries or [])]).casefold()
    terms = [term for term in re.findall(r"[a-z0-9]+", query) if len(term) >= 3]
    if not terms:
        return []

    def entity_name(entity_id: str) -> str:
        nodes = knowledge_graph.get_neighborhood(entity_id, depth=0).get("nodes", [])
        node = next((item for item in nodes if item.get("entity_id") == entity_id), None)
        return str((node or {}).get("name") or "an entity")

    results = []
    for conflict in sql_store.get_memory_conflicts(
        plan.account_ids, insight_type="relationship"
    ):
        if conflict["insight_type"] != "relationship":
            continue
        subject_name = entity_name(conflict["subject"])
        predicate = str(conflict["predicate"]).replace("_", " ")
        candidate_names = [entity_name(row["value"]) for row in conflict["candidates"]]
        searchable = " ".join([subject_name, predicate, *candidate_names]).casefold()
        if not any(term in searchable for term in terms):
            continue
        for candidate, target_name in zip(conflict["candidates"], candidate_names):
            results.append({
                **candidate,
                "subject": subject_name,
                "predicate": predicate,
                "value": target_name,
                "evidence": f"{subject_name} {predicate} {target_name}",
                "conflict_status": "unresolved conflict",
                "corroborating_sources": 1,
                "row_type": "memory_insight",
            })
    return results


def retrieve_graph_facts(
    plan: QueryPlan,
    sql_rows: Optional[list[dict[str, Any]]] = None,
) -> list[str]:
    """Describe graph neighborhoods for mentioned entities and SQL-selected opportunities."""
    if not plan.account_ids:
        return []

    scope = _account_scope(plan)
    node_ids: list[str] = []
    seed_ids = list(plan.entity_ids)
    for row in sql_rows or []:
        if row.get("row_type") != "opportunity":
            continue
        opportunity_id = str(row.get("opportunity_id") or "")
        account_id = str(row.get("account_id") or "")
        if opportunity_id and account_id and (scope is None or account_id in scope):
            seed_ids.append(opportunity_id)

    for entity_id in dict.fromkeys(seed_ids):
        hood = knowledge_graph.get_neighborhood(entity_id, depth=_GRAPH_DEPTH)
        for node in hood.get("nodes", []):
            if node.get("type") not in _FACT_NODE_TYPES:
                continue
            if not _node_in_scope(node, scope):
                continue
            if node["entity_id"] not in node_ids:
                node_ids.append(node["entity_id"])

    if not node_ids:
        return []
    return knowledge_graph.describe_subgraph(node_ids)[:_MAX_GRAPH_FACTS]


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #

def retrieve(plan: QueryPlan) -> RetrievedContext:
    """Dispatch by route: structured -> SQL + graph; unstructured -> vector + graph; hybrid -> all three.
    Returns a RetrievedContext."""
    route = plan.route if plan.route in settings.ROUTES else "hybrid"
    ctx = RetrievedContext()
    recommendation_request = is_recommendation_request(plan.query)

    # Each retriever is isolated: one failing store should not sink the whole answer.
    if route in ("structured", "hybrid") or recommendation_request:
        try:
            ctx.sql_rows = retrieve_structured(plan)
        except Exception:
            logger.exception("Structured retrieval failed")
    has_opportunity_rows = any(row.get("row_type") == "opportunity" for row in ctx.sql_rows)
    if route in ("unstructured", "hybrid") or (recommendation_request and has_opportunity_rows):
        try:
            ctx.chunks = retrieve_unstructured(plan, ctx.sql_rows)
        except Exception:
            logger.exception("Unstructured retrieval failed")
    try:
        ctx.graph_facts = retrieve_graph_facts(plan, ctx.sql_rows)
    except Exception:
        logger.exception("Graph retrieval failed")
    try:
        memory_query = "\n".join(
            query for query in [plan.query, *(plan.sub_queries or [])] if query
        )
        ctx.memory_insights = sql_store.get_memory_insights(
            memory_query,
            account_ids=plan.account_ids,
            opportunity_ids=plan.opportunity_ids,
            time_range=plan.time_range,
        )
        ctx.memory_insights.extend(_relationship_conflict_insights(plan))
    except Exception:
        logger.exception("Structured memory retrieval failed")

    logger.info(
        "retrieve[%s]: %d sql rows, %d chunks, %d graph facts, %d memory insights",
        route, len(ctx.sql_rows), len(ctx.chunks), len(ctx.graph_facts),
        len(ctx.memory_insights),
    )
    return ctx