"""Ontology-aware relevance checks shared by input and output guardrails.

The lexical check is deliberately backed by the live knowledge graph: account,
contact and opportunity names, aliases, record IDs and account domains all count
as evidence. A small sales vocabulary covers ontology-level questions that do
not name a particular record. Ambiguous text can additionally be classified by
the System-1 decision model.
"""
from __future__ import annotations

import re

from schemas import GuardrailResult
from src.storage import knowledge_graph

DOMAIN_REJECTION_MESSAGE = (
    "I can only help with questions about this sales workspace, its accounts, "
    "opportunities, contacts, meetings, emails, pipeline, and sales follow-ups."
)

# These are task/domain terms, not a substitute for entity matching. Keep code
# and general-assistant requests out even when a decision provider is absent.
_SALES_TERMS_RE = re.compile(
    r"\b(?:sales|crm|account|accounts|customer|customers|prospect|prospects|"
    r"opportunit(?:y|ies)|deal|deals|pipeline|forecast|quota|revenue|"
    r"closed[\s-]?(?:won|lost)|negotiation|renewal|contract|pricing|"
    r"objection|objections|stakeholder|stakeholders|meeting|meetings|"
    r"email|emails|follow[\s-]?up|next steps?|action items?|close date|"
    r"loss reason|stage|amount|owner|rep|territory|lead|leads)\b",
    re.IGNORECASE,
)
_CONTEXTUAL_FOLLOW_UP_RE = re.compile(
    r"^\s*(?:why|how|when|where|who|what next|then what|tell me more|"
    r"say more|elaborate|continue|go on|and|what about (?:it|that|them|they)|"
    r"how about (?:it|that|them|they)|same for|what happened next)\b[?.!\s]*",
    re.IGNORECASE,
)
_OBVIOUSLY_OFF_TOPIC_RE = re.compile(
    r"\b(?:calculator|sql injection|web\s*app|website|mobile app|video game|"
    r"poem|poetry|song|recipe|cook|weather|capital of|math homework|"
    r"essay|vacation|travel itinerary)\b",
    re.IGNORECASE,
)
_SOFTWARE_TASK_RE = re.compile(
    r"\b(?:write|build|create|develop|implement|debug|code|program)\b"
    r"[^\n.!?]{0,60}\b(?:python|javascript|java|html|css|script|function|"
    r"application|software|source code)\b"
    r"|\b(?:python|javascript|java|html|css)\s+(?:code|script|function|application)\b",
    re.IGNORECASE,
)
_SAFE_OUTPUT_PREFIXES = (
    "i could not find",
    "i couldn't find",
    "i could not verify",
    "i don't know",
    "i do not know",
    "sorry,",
    "the data store is empty",
)

def _is_obviously_off_topic(text: str) -> bool:
    """Match explicit non-sales tasks without rejecting ordinary sales language.

    In particular, "program window" is a project constraint, not a request to
    write a program, and "game plan" can be ordinary sales advice.
    """
    return bool(
        _OBVIOUSLY_OFF_TOPIC_RE.search(text or "")
        or _SOFTWARE_TASK_RE.search(text or "")
    )


def ontology_entity_ids(text: str) -> list[str]:
    """Resolve names, aliases, IDs and domains through the current ontology."""
    return knowledge_graph.find_entities_in_text(text or "")


def ontology_prompt_text(text: str = "") -> str:
    """Return a compact ontology description, optionally focused on `text`."""
    graph = knowledge_graph._graph()
    if graph is None:
        return "Ontology unavailable; expected types: account, opportunity, contact, email, meeting."
    lines: list[str] = []
    focused = set(ontology_entity_ids(text)) if text else set()
    for node_id, data in graph.nodes(data=True):
        if data.get("type") not in {"account", "opportunity", "contact"}:
            continue
        if focused and node_id not in focused:
            continue
        attrs = data.get("attributes") or {}
        label = f"{node_id} | {data.get('type')} | {data.get('name') or node_id}"
        if attrs.get("account_id") and data.get("type") != "account":
            label += f" | account={attrs['account_id']}"
        if attrs.get("domain"):
            label += f" | domain={attrs['domain']}"
        lines.append(label)
        if len(lines) >= 40:
            break
    if not lines and not focused:
        for node_id, data in graph.nodes(data=True):
            if data.get("type") not in {"account", "opportunity", "contact"}:
                continue
            lines.append(f"{node_id} | {data.get('type')} | {data.get('name') or node_id}")
            if len(lines) >= 40:
                break
    return "ONTOLOGY ENTITIES (id | type | name | ownership/domain):\n" + (
        "\n".join(lines) if lines else "(no searchable entities)"
    )


def has_domain_evidence(text: str, entity_ids: list[str] | None = None) -> bool:
    """Whether text contains ontology entities or unambiguous sales terminology."""
    if _SALES_TERMS_RE.search(text or ""):
        return True
    return bool(ontology_entity_ids(text) if entity_ids is None else entity_ids)


def check_input_relevance(
    query: str,
    *,
    entity_ids: list[str] | None = None,
) -> GuardrailResult:
    """Reject non-sales requests before routing, retrieval or answer generation."""
    text = (query or "").strip()
    if _is_obviously_off_topic(text):
        relevant = False
    elif has_domain_evidence(text, entity_ids) or _CONTEXTUAL_FOLLOW_UP_RE.match(text):
        relevant = True
    else:
        # No ontology/domain evidence: fail closed rather than silently turning
        # this scoped application into a general assistant.
        relevant = False
    if relevant:
        return GuardrailResult(passed=True, sanitized_text=text)
    return GuardrailResult(
        passed=False,
        reason=DOMAIN_REJECTION_MESSAGE,
        sanitized_text="",
        flags=["out_of_domain"],
    )


def check_output_relevance(answer: str) -> GuardrailResult:
    """Ensure a generated response stays within the sales ontology as well."""
    text = (answer or "").strip()
    lowered = text.lower()
    if _is_obviously_off_topic(text):
        relevant = False
    elif lowered.startswith(_SAFE_OUTPUT_PREFIXES) or has_domain_evidence(text):
        relevant = True
    else:
        relevant = False
    if relevant:
        return GuardrailResult(passed=True, sanitized_text=text)
    return GuardrailResult(
        passed=False,
        reason="generated answer is outside the sales workspace",
        sanitized_text=DOMAIN_REJECTION_MESSAGE,
        flags=["out_of_domain:output"],
    )
