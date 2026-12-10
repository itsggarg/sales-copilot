"""Shared data contracts. Every module imports its types from here."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RawRecord:
    source_type: str            # crm_account | crm_contact | crm_opportunity | crm_opportunity_history | email | meeting
    source_file: str            # path relative to data/raw/, e.g. "crm/opportunities.csv"
    record_id: str              # e.g. "OPP-001", "EM-0002", "MT-0001"
    content: str                # main text (email body, transcript text, or "" for CRM rows)
    metadata: dict[str, Any] = field(default_factory=dict)   # all other fields of the record


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_type: str            # email | meeting_transcript | meeting_summary
    source_file: str
    source_record_id: str       # email_id or meeting_id
    account_id: Optional[str] = None
    opportunity_id: Optional[str] = None
    timestamp: Optional[str] = None      # ISO 8601 UTC
    metadata: dict[str, Any] = field(default_factory=dict)   # speaker, subject, ...
    score: float = 0.0          # filled by retrieval / synthesizer


@dataclass
class Entity:
    entity_id: str              # canonical id, e.g. "ACC-001"
    type: str                   # account | contact | opportunity | meeting | email
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)


@dataclass
class Relation:
    from_id: str
    to_id: str
    relation_type: str          # works_at | belongs_to | has_contact | attended_by | about | sent_by
    source_file: str = ""
    source_record_id: str = ""


@dataclass
class User:
    user_id: str
    name: str
    role: str                   # rep | manager
    allowed_account_ids: list[str] = field(default_factory=list)   # ["*"] = all


@dataclass
class QueryPlan:
    query: str
    route: str                  # structured | unstructured | hybrid
    entity_ids: list[str] = field(default_factory=list)
    account_ids: list[str] = field(default_factory=list)
    opportunity_ids: list[str] = field(default_factory=list)
    time_range: Optional[tuple[str, str]] = None     # (start_iso, end_iso)
    sub_queries: list[str] = field(default_factory=list)
    sql_hint: Optional[str] = None                   # e.g. "closed_lost_in_range"
    conversation_summary: str = ""


@dataclass
class RetrievedContext:
    sql_rows: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    graph_facts: list[str] = field(default_factory=list)
    memory_insights: list[dict[str, Any]] = field(default_factory=list)
    conversation_summary: str = ""


@dataclass
class ExtractedInsight:
    source_type: str
    source_file: str
    source_record_id: str
    insight_type: str
    subject: str
    predicate: str
    value: str
    evidence: str
    sentiment: Optional[str] = None
    occurred_at: Optional[str] = None
    account_id: Optional[str] = None
    opportunity_id: Optional[str] = None


@dataclass
class StructuredAnswer:
    answer: str
    status: str
    follow_up_question: Optional[str] = None


@dataclass
class GuardrailResult:
    passed: bool
    reason: str = ""
    sanitized_text: str = ""
    flags: list[str] = field(default_factory=list)


@dataclass
class AnswerResult:
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)   # {id, label, source_type, source_file, snippet}
    guardrail_flags: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)           # plan, context, prompt (when --debug)
    structured_response: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChangeSet:
    new: list[str] = field(default_factory=list)        # paths relative to data/raw/
    modified: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)


@dataclass
class RefreshSummary:
    files_added: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    n_records: int = 0
    n_chunks: int = 0
    n_entities: int = 0
    duration_sec: float = 0.0
    warnings: list[str] = field(default_factory=list)
