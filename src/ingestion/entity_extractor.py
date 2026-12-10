"""Pull entities and relations out of records.

Entity ids:
    ACC-/CON-/OPP-    CRM rows (canonical ids straight from the CSVs)
    EM-/MT-           the email or meeting itself
    EXT:<email>       an outside person not (yet) matched to a CRM contact
    INT:<email>       one of our own users (from users.json / internal domains)
    LLM:<type>:<key>  a mention found by the LLM in free text

Nothing is merged here. storage.entity_resolver.resolve_entities turns EXT:/LLM: ids into
canonical ones (by email, then domain, then fuzzy name).
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Iterable, Optional

import settings
from schemas import Entity, RawRecord, Relation
from src.utils.logger import get_logger

logger = get_logger(__name__)

_EMAIL_RE = re.compile(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+")
_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|ltd|limited|llc|llp|plc|corp|corporation|co|company|gmbh|sa|ag|pvt)\b\.?",
    re.IGNORECASE,
)

_TYPE_ALIASES = {
    "account": "account", "accounts": "account",
    "contact": "contact", "contacts": "contact",
    "opportunity": "opportunity", "opportunities": "opportunity",
    "opportunity_history": "opportunity_history", "history": "opportunity_history",
    "email": "email", "emails": "email",
    "meeting": "meeting", "meetings": "meeting", "transcript": "meeting",
    "transcripts": "meeting", "meeting_transcript": "meeting",
}

_LLM_MAX_CHARS = int(getattr(settings, "ENTITY_LLM_MAX_CHARS", 6000))
_LLM_MAX_FAILURES = 3  # consecutive failures before LLM extraction is switched off for the run
_llm_state = {"last_failed": False}

_LLM_SCHEMA_HINT = {
    "companies": [{"name": "string", "domain": "string or null"}],
    "people": [{"name": "string", "email": "string or null", "company": "string or null"}],
    "opportunities": [{"name": "string", "company": "string or null"}],
}

_LLM_SYSTEM = (
    "You extract named entities from sales emails and meeting transcripts. "
    "Return JSON only, shaped exactly like: "
    + json.dumps(_LLM_SCHEMA_HINT)
    + ". Include only companies, people and opportunities that are explicitly named in the text. "
    "Do not guess emails or domains. Use empty lists when nothing is found."
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def _clean(val: Any) -> Any:
    if isinstance(val, str):
        val = val.strip()
        return val or None
    return val


def _email_of(val: Any) -> Optional[str]:
    """'a@b.com', 'Name <a@b.com>' or {'email': ...} -> 'a@b.com' (lowercase)."""
    if isinstance(val, dict):
        val = val.get("email") or val.get("address")
    val = _clean(val)
    if not isinstance(val, str):
        return None
    m = _EMAIL_RE.search(val)
    return m.group(0).lower() if m else None


def _name_of(val: Any) -> Optional[str]:
    if isinstance(val, dict):
        return _clean(val.get("name"))
    if isinstance(val, str) and "<" in val:
        return _clean(val.split("<", 1)[0].strip().strip('"'))
    return None


def _domain_of(email: Optional[str]) -> Optional[str]:
    return email.split("@", 1)[1] if email and "@" in email else None


def normalize_name(name: Any) -> str:
    """'Figma Inc.' -> 'figma'. Kept local so ingestion doesn't import storage."""
    s = str(name or "").lower()
    s = _SUFFIX_RE.sub(" ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def _as_list(val: Any) -> list:
    if val is None or val == "":
        return []
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("["):
            try:
                return list(json.loads(s))
            except ValueError:
                pass
        return [p for p in re.split(r"[;,]", s) if p.strip()]
    if isinstance(val, (list, tuple, set)):
        return list(val)
    return [val]


def _fields_of(cls) -> set[str]:
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    for attr in ("model_fields", "__fields__"):
        f = getattr(cls, attr, None)
        if f:
            return set(f)
    return set()


def _entity(entity_id: str, etype: str, name: Optional[str], attributes: dict) -> Entity:
    kwargs = {"entity_id": entity_id, "type": etype, "name": name or entity_id,
              "attributes": {k: v for k, v in attributes.items() if v is not None}}
    accepted = _fields_of(Entity)
    return Entity(**{k: v for k, v in kwargs.items() if not accepted or k in accepted})


def _relation(from_id: str, to_id: str, relation_type: str) -> Relation:
    return Relation(from_id=from_id, to_id=to_id, relation_type=relation_type)


def _data(record: RawRecord) -> dict[str, Any]:
    """Flatten RawRecord.metadata (plus any nested row/fields/data/payload dict)."""
    data: dict[str, Any] = {}
    meta = getattr(record, "metadata", None) or {}
    for key in ("row", "fields", "data", "payload"):
        if isinstance(meta.get(key), dict):
            data.update(meta[key])
    data.update({k: v for k, v in meta.items() if k not in ("row", "fields", "data", "payload")})
    for attr in ("record_id", "source_type", "source_file", "content"):
        val = getattr(record, attr, None)
        if val is not None and data.get(attr) in (None, ""):
            data[attr] = val
    return data


def _record_type(record: RawRecord, data: dict[str, Any]) -> Optional[str]:
    sf = Path(str(data.get("source_file") or ""))
    for cand in (getattr(record, "source_type", None), data.get("source_type"),
                 data.get("record_type"), sf.stem, sf.parent.name):
        key = str(cand or "").strip().lower()
        if key in _TYPE_ALIASES:
            return _TYPE_ALIASES[key]
    if "meeting_id" in data or "attendees" in data:
        return "meeting"
    if "email_id" in data or "from" in data:
        return "email"
    return None


def _record_id(record: RawRecord, data: dict[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        val = _clean(data.get(key))
        if val:
            return str(val)
    val = _clean(getattr(record, "record_id", None))
    return str(val) if val else None


@lru_cache(maxsize=1)
def _internal() -> tuple[frozenset[str], frozenset[str]]:
    """(internal emails, internal domains) from users.json plus settings.INTERNAL_DOMAINS."""
    emails: set[str] = set()
    domains = {d.lower() for d in getattr(settings, "INTERNAL_DOMAINS", None) or []}
    raw_dir = Path(getattr(settings, "RAW_DIR", None) or "data/raw")
    users_path = Path(getattr(settings, "USERS_FILE", None) or raw_dir / "users.json")
    try:
        payload = json.loads(users_path.read_text(encoding="utf-8"))
        users = payload.get("users", payload) if isinstance(payload, dict) else payload
        for u in users or []:
            e = _email_of(u.get("email")) if isinstance(u, dict) else None
            if e:
                emails.add(e)
                domains.add(_domain_of(e))
    except FileNotFoundError:
        logger.info("users.json not found at %s; no internal users known", users_path)
    except (ValueError, AttributeError) as exc:
        logger.warning("Could not read %s: %s", users_path, exc)
    return frozenset(emails), frozenset(d for d in domains if d)


def _is_internal(email: str) -> bool:
    emails, domains = _internal()
    return email in emails or _domain_of(email) in domains


def _participants(rtype: str, data: dict[str, Any]) -> list[tuple[str, str, Optional[str]]]:
    """[(role, email, name)] for an email (from/to/cc) or a meeting (attendee/organizer)."""
    out: list[tuple[str, str, Optional[str]]] = []
    if rtype == "email":
        sources = [("from", data.get("from") or data.get("from_email") or data.get("sender"))]
        sources += [("to", v) for v in _as_list(data.get("to") or data.get("recipients"))]
        sources += [("cc", v) for v in _as_list(data.get("cc"))]
    elif rtype == "meeting":
        sources = [("attendee", v) for v in _as_list(data.get("attendees"))]
        if data.get("organizer"):
            sources.append(("organizer", data.get("organizer")))
    else:
        return out
    seen: set[tuple[str, str]] = set()
    for role, raw in sources:
        email = _email_of(raw)
        if email and (role, email) not in seen:
            seen.add((role, email))
            out.append((role, email, _name_of(raw)))
    return out


def _person_id(email: str) -> str:
    return f"{'INT' if _is_internal(email) else 'EXT'}:{email}"


def _free_text(rtype: str, data: dict[str, Any]) -> str:
    parts: list[str] = []
    if rtype == "email":
        parts += [data.get("subject"), data.get("body") or data.get("content")]
    elif rtype == "meeting":
        parts += [data.get("title"), data.get("summary")]
        content = data.get("content")
        if content:
            parts.append(content)
        else:
            for turn in _as_list(data.get("transcript")):
                if isinstance(turn, dict):
                    parts.append(f"{turn.get('speaker', '')}: {turn.get('text', '')}")
    return "\n".join(str(p) for p in parts if p)


# --------------------------------------------------------------------------- #
# Rule-based extraction
# --------------------------------------------------------------------------- #

def extract_entities_rule_based(record: RawRecord) -> list[Entity]:
    """Deterministic extraction.

    CRM rows -> account / contact / opportunity entities (id = the CRM id).
    Emails -> contact-like entities from from/to/cc addresses and the email entity itself.
    Meetings -> meeting entity plus attendee entities (email-based).
    Entities for unknown people get a temporary id (e.g. "EXT:<email>") for the resolver to merge.
    Our own users get "INT:<email>" so they never get merged into a customer account.
    """
    data = _data(record)
    rtype = _record_type(record, data)
    source_file = str(data.get("source_file") or "")
    out: list[Entity] = []

    if rtype == "account":
        acc_id = _record_id(record, data, "account_id")
        if acc_id:
            domain = _clean(data.get("domain"))
            out.append(_entity(acc_id, "account", _clean(data.get("name")), {
                "domain": domain.lower() if domain else None,
                "industry": _clean(data.get("industry")),
                "owner_user_id": _clean(data.get("owner_user_id")),
                "source_file": source_file,
            }))

    elif rtype == "contact":
        con_id = _record_id(record, data, "contact_id")
        if con_id:
            email = _email_of(data.get("email"))
            out.append(_entity(con_id, "contact", _clean(data.get("full_name")), {
                "email": email,
                "domain": _domain_of(email),
                "account_id": _clean(data.get("account_id")),
                "title": _clean(data.get("title")),
                "is_primary": _clean(data.get("is_primary")),
                "source_file": source_file,  # phone deliberately left out (PII)
            }))

    elif rtype == "opportunity":
        opportunity_id = _record_id(record, data, "opportunity_id")
        if opportunity_id:
            out.append(_entity(opportunity_id, "opportunity", _clean(data.get("name")), {
                "account_id": _clean(data.get("account_id")),
                "primary_contact_id": _clean(data.get("primary_contact_id")),
                "stage": _clean(data.get("stage")),
                "amount": _clean(data.get("amount")),
                "currency": _clean(data.get("currency")),
                "loss_reason": _clean(data.get("loss_reason")),
                "created_date": _clean(data.get("created_date")),
                "close_date": _clean(data.get("close_date")),
                "last_modified": _clean(data.get("last_modified")),
                "source_file": source_file,
            }))

    elif rtype in ("email", "meeting"):
        rec_id = _record_id(record, data, "email_id" if rtype == "email" else "meeting_id")
        if not rec_id:
            return out
        if rtype == "email":
            out.append(_entity(rec_id, "email", _clean(data.get("subject")), {
                "thread_id": _clean(data.get("thread_id")),
                "sent_at": _clean(data.get("sent_at") or data.get("date")),
                "from_email": _email_of(data.get("from") or data.get("from_email")),
                "source_file": source_file,
            }))
        else:
            out.append(_entity(rec_id, "meeting", _clean(data.get("title")), {
                "start_time": _clean(data.get("start_time") or data.get("date")),
                "end_time": _clean(data.get("end_time")),
                "source_tool": _clean(data.get("source_tool")),
                "source_file": source_file,
            }))

        seen: set[str] = set()
        for _role, email, name in _participants(rtype, data):
            if email in seen:
                continue
            seen.add(email)
            internal = _is_internal(email)
            out.append(_entity(_person_id(email), "contact", name or email, {
                "email": email,
                "domain": _domain_of(email),
                "internal": internal,
                "unresolved": not internal,
                "seen_in": rec_id,
                "source_file": source_file,
            }))

    # opportunity_history rows carry no new entity; they only update an opportunity's timeline.
    return out


# --------------------------------------------------------------------------- #
# LLM extraction
# --------------------------------------------------------------------------- #

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", normalize_name(text)).strip("-")


def extract_entities_llm(text: str) -> list[Entity]:
    """Use llm.client.chat_json(role="entity_extractor") to find company, person and opportunity
    mentions in free text (email body / transcript).

    Expected JSON: {"companies": [...], "people": [...], "opportunities": [...]}. Returns Entities with
    temporary ids; failures (bad JSON, rate limit) return [] and log a warning, never crash ingestion.
    """
    _llm_state["last_failed"] = False
    if not text or not text.strip():
        return []
    try:
        from src.llm.client import chat_json  # imported lazily so use_llm=False needs no LLM setup

        result = chat_json(
            "entity_extractor",
            [{"role": "system", "content": _LLM_SYSTEM},
             {"role": "user", "content": text[:_LLM_MAX_CHARS]}],
            schema_hint=_LLM_SCHEMA_HINT,
        )
        if not isinstance(result, dict):
            raise ValueError(f"expected a JSON object, got {type(result).__name__}")

        entities: dict[str, Entity] = {}

        def items(key: str) -> Iterable[dict]:
            for it in result.get(key) or []:
                if isinstance(it, str):
                    it = {"name": it}
                if isinstance(it, dict) and _clean(it.get("name")):
                    yield it

        for it in items("companies"):
            slug = _slug(it["name"])
            if slug:
                domain = _clean(it.get("domain"))
                entities.setdefault(f"LLM:account:{slug}", _entity(
                    f"LLM:account:{slug}", "account", it["name"].strip(),
                    {"domain": domain.lower() if domain else None, "source": "llm", "unresolved": True}))

        for it in items("people"):
            email = _email_of(it.get("email"))
            if email:
                eid = _person_id(email)
            else:
                slug = _slug(it["name"])
                if not slug:
                    continue
                eid = f"LLM:contact:{slug}"
            entities.setdefault(eid, _entity(eid, "contact", it["name"].strip(), {
                "email": email, "domain": _domain_of(email),
                "company": _clean(it.get("company")), "source": "llm", "unresolved": True}))

        for it in items("opportunities"):
            slug = _slug(f"{it.get('company') or ''} {it['name']}")
            if slug:
                entities.setdefault(f"LLM:opportunity:{slug}", _entity(
                    f"LLM:opportunity:{slug}", "opportunity", it["name"].strip(),
                    {"company": _clean(it.get("company")), "source": "llm", "unresolved": True}))

        return list(entities.values())
    except Exception as exc:  # bad JSON, rate limit, network, missing config ...
        logger.warning("LLM entity extraction failed (%s: %s); continuing without it",
                       type(exc).__name__, exc)
        _llm_state["last_failed"] = True
        return []


# --------------------------------------------------------------------------- #
# Relations
# --------------------------------------------------------------------------- #

def _mentioned(needle: str, haystack: str) -> bool:
    return bool(needle) and len(needle) >= 3 and re.search(
        rf"(?<![\w.-]){re.escape(needle)}(?![\w-])", haystack) is not None


def extract_relations(record: RawRecord, entities: list[Entity]) -> list[Relation]:
    """Build relations for one record.

    contact -works_at-> account, opportunity -belongs_to-> account, opportunity -has_contact-> contact,
    email -sent_by-> contact, email -sent_to-> contact, email -about-> opportunity/account (if mentioned),
    meeting -attended_by-> contact, meeting -about-> opportunity/account,
    email/meeting -mentions-> LLM-found entities.

    `entities` should hold this record's entities plus any known CRM accounts, contacts and
    opportunities (extract_all passes both), so participants map to CRM contact ids and mentions to
    accounts/opportunities. Participants not found that way point at their EXT:/INT: id.
    """
    data = _data(record)
    rtype = _record_type(record, data)
    rels: list[Relation] = []

    if rtype == "contact":
        con_id = _record_id(record, data, "contact_id")
        acc_id = _clean(data.get("account_id"))
        if con_id and acc_id:
            rels.append(_relation(con_id, str(acc_id), "works_at"))
        return rels

    if rtype == "opportunity":
        opportunity_id = _record_id(record, data, "opportunity_id")
        if opportunity_id:
            acc_id = _clean(data.get("account_id"))
            con_id = _clean(data.get("primary_contact_id"))
            if acc_id:
                rels.append(_relation(opportunity_id, str(acc_id), "belongs_to"))
            if con_id:
                rels.append(_relation(opportunity_id, str(con_id), "has_contact"))
        return rels

    if rtype not in ("email", "meeting"):
        return rels

    rec_id = _record_id(record, data, "email_id" if rtype == "email" else "meeting_id")
    if not rec_id:
        return rels

    def etype(e: Entity) -> str:
        return str(getattr(e, "type", "")).lower()

    def attrs(e: Entity) -> dict:
        return getattr(e, "attributes", None) or {}

    # email -> best person id (a CRM contact wins over EXT:/INT:)
    person_by_email: dict[str, str] = {}
    for e in entities:
        email = attrs(e).get("email")
        if etype(e) == "contact" and email:
            current = person_by_email.get(email)
            if current is None or (":" in current and ":" not in e.entity_id):
                person_by_email[email] = e.entity_id

    accounts = [e for e in entities if etype(e) == "account" and not e.entity_id.startswith("LLM:")]
    opportunities = [e for e in entities if etype(e) == "opportunity" and not e.entity_id.startswith("LLM:")]
    account_by_domain = {attrs(a)["domain"]: a.entity_id for a in accounts if attrs(a).get("domain")}

    about_accounts: set[str] = set()
    for role, email, _name in _participants(rtype, data):
        pid = person_by_email.get(email) or _person_id(email)
        if rtype == "email":
            rels.append(_relation(rec_id, pid, "sent_by" if role == "from" else "sent_to"))
        else:
            rels.append(_relation(rec_id, pid, "attended_by"))
        if not _is_internal(email):
            acc = account_by_domain.get(_domain_of(email))
            if acc:
                about_accounts.add(acc)

    # Account / opportunity mentions in subject, title and text.
    text = _free_text(rtype, data).lower()
    for a in accounts:
        name_key = normalize_name(a.name)
        domain = attrs(a).get("domain")
        if _mentioned(name_key, normalize_name(text)) or (domain and _mentioned(domain, text)):
            about_accounts.add(a.entity_id)
    for acc in sorted(about_accounts):
        rels.append(_relation(rec_id, acc, "about"))

    # An opportunity counts only if its name is mentioned AND its account is one this record is about,
    # so a generic name like "Enterprise Q4" can't pull in another customer's opportunity.
    for d in opportunities:
        opportunity_acc = attrs(d).get("account_id")
        if opportunity_acc in about_accounts and _mentioned(normalize_name(d.name), normalize_name(text)):
            rels.append(_relation(rec_id, d.entity_id, "about"))

    for e in entities:
        if e.entity_id.startswith("LLM:"):
            rels.append(_relation(rec_id, e.entity_id, "mentions"))

    return rels


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def _merge_into(store: dict[str, Entity], ent: Entity) -> None:
    """Same id seen twice (e.g. one outsider on many emails): keep one, fill gaps, record sightings."""
    existing = store.get(ent.entity_id)
    if existing is None:
        store[ent.entity_id] = ent
        return
    ea, na = existing.attributes, ent.attributes
    for k, v in na.items():
        if k == "seen_in":
            seen = ea.get("seen_in")
            seen = seen if isinstance(seen, list) else [seen] if seen else []
            if v not in seen:
                seen.append(v)
            ea["seen_in"] = seen
        elif ea.get(k) in (None, ""):
            ea[k] = v
    if (not existing.name or existing.name == existing.entity_id or "@" in existing.name) \
            and ent.name and "@" not in ent.name:
        existing.name = ent.name


def extract_all(
    records: list[RawRecord],
    use_llm: bool = True,
    known_entities: Optional[list[Entity]] = None,
) -> tuple[list[Entity], list[Relation]]:
    """Run rule-based (and optionally LLM) extraction over all records and return (entities, relations).

    Entities are NOT yet merged; call storage.entity_resolver.resolve_entities next.

    known_entities: CRM accounts/contacts/opportunities already in the store (e.g. from SQL or the
    graph). Pass them on an incremental refresh that only touched emails or meetings, so
    participants still map to CRM contacts. They are used for lookups only, not returned.
    """
    per_record: list[tuple[RawRecord, list[Entity]]] = []
    for rec in records:
        try:
            per_record.append((rec, extract_entities_rule_based(rec)))
        except Exception as exc:
            logger.warning("Rule-based extraction failed for %s: %s",
                           getattr(rec, "record_id", "?"), exc)
            per_record.append((rec, []))

    # Reference index: CRM entities from this batch, plus known ones (batch wins).
    reference: dict[str, Entity] = {}
    for e in known_entities or []:
        if str(getattr(e, "type", "")).lower() in ("account", "contact", "opportunity") and ":" not in e.entity_id:
            reference[e.entity_id] = e
    for _rec, ents in per_record:
        for e in ents:
            if e.type in ("account", "contact", "opportunity") and ":" not in e.entity_id:
                reference[e.entity_id] = e
    known_contact_emails = {
        e.attributes.get("email") for e in reference.values()
        if e.type == "contact" and e.attributes.get("email")
    }

    entities: dict[str, Entity] = {}
    relations: list[Relation] = []
    seen_rel: set[tuple[tuple[str, str, str], str, str]] = set()
    llm_failures = 0

    for rec, ents in per_record:
        # A participant whose email belongs to a CRM contact is that contact, not an EXT entity.
        ents = [e for e in ents
                if not (e.entity_id.startswith("EXT:") and e.attributes.get("email") in known_contact_emails)]

        llm_ents: list[Entity] = []
        if use_llm and llm_failures < _LLM_MAX_FAILURES:
            data = _data(rec)
            rtype = _record_type(rec, data)
            if rtype in ("email", "meeting"):
                text = _free_text(rtype, data)
                if text.strip():
                    llm_ents = extract_entities_llm(text)
                    # Repeated errors usually mean quota or config trouble: stop calling the LLM.
                    llm_failures = llm_failures + 1 if _llm_state["last_failed"] else 0
                    if llm_failures >= _LLM_MAX_FAILURES:
                        logger.warning("LLM extraction failed %d times in a row; "
                                       "skipping it for the rest of this run", _LLM_MAX_FAILURES)

        for e in ents + llm_ents:
            _merge_into(entities, e)

        context = ents + llm_ents + [r for r in reference.values() if r.entity_id not in
                                     {e.entity_id for e in ents}]
        try:
            for rel in extract_relations(rec, context):
                if not rel.source_file:
                    rel = dataclasses.replace(
                        rel,
                        source_file=rec.source_file,
                        source_record_id=rec.record_id,
                    )
                key = (rel.from_id, rel.to_id, rel.relation_type)
                source_key = (key, rel.source_file, rel.source_record_id)
                if source_key not in seen_rel and rel.from_id != rel.to_id:
                    seen_rel.add(source_key)
                    relations.append(rel)
        except Exception as exc:
            logger.warning("Relation extraction failed for %s: %s",
                           getattr(rec, "record_id", "?"), exc)

    ents_out = list(entities.values())
    unresolved = sum(1 for e in ents_out if e.attributes.get("unresolved"))
    logger.info("extract_all: %d entities (%d unresolved), %d relations from %d records",
                len(ents_out), unresolved, len(relations), len(records))
    return ents_out, relations