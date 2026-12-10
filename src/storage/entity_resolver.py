"""Entity resolution: merge duplicate entities and link unstructured data to accounts/opportunities.

Pipeline order:
    entities, relations = entity_extractor.extract_all(records)
    entities  = resolve_entities(entities)
    relations = resolve_relations(relations, entities)      # remap EXT:/LLM: ids
    index     = build_entity_index(entities)
    links     = link_all(records, index)                    # {record_id: (account_id, opportunity_id)}
    chunks    = link_unstructured_to_entities(chunks, links)
    sql_store.upsert_records(records, links)
"""
from __future__ import annotations

import copy
import dataclasses
from datetime import date, datetime, timedelta, timezone
import re
from typing import Any, Iterable, Optional

import settings
from src.ingestion.entity_extractor import (
    _data, _domain_of, _free_text, _is_internal, _participants, _record_type,
)
from schemas import Chunk, Entity, RawRecord, Relation
from src.utils.logger import get_logger

try:
    from rapidfuzz import fuzz as _fuzz

    def _ratio(a: str, b: str) -> float:
        return float(_fuzz.token_sort_ratio(a, b))

    def _partial(a: str, b: str) -> float:
        return float(_fuzz.partial_ratio(a, b))
except ImportError:  # pragma: no cover - rapidfuzz is in requirements.txt
    from difflib import SequenceMatcher

    def _ratio(a: str, b: str) -> float:
        return 100.0 * SequenceMatcher(None, " ".join(sorted(a.split())),
                                       " ".join(sorted(b.split()))).ratio()

    def _partial(a: str, b: str) -> float:
        short, long_ = sorted((a, b), key=len)
        best = 0.0
        for i in range(max(1, len(long_) - len(short) + 1)):
            best = max(best, SequenceMatcher(None, short, long_[i:i + len(short)]).ratio())
        return 100.0 * best

logger = get_logger(__name__)

FUZZY_THRESHOLD = float(getattr(settings, "FUZZY_MATCH_THRESHOLD", 90))
# Days after close_date during which a record still counts toward that opportunity (follow-ups,
# post-mortems). Set OPPORTUNITY_WINDOW_GRACE_DAYS = 0 in settings for a strict open period.
OPPORTUNITY_GRACE_DAYS = int(getattr(settings, "OPPORTUNITY_WINDOW_GRACE_DAYS", 14))

_SUFFIXES = (
    "inc", "incorporated", "ltd", "limited", "llc", "llp", "plc", "corp", "corporation",
    "co", "company", "gmbh", "ag", "sa", "bv", "pvt", "pty", "group", "holdings",
)
_SUFFIX_RE = re.compile(rf"\b(?:{'|'.join(_SUFFIXES)})\b")
_MIN_NAME_LEN = 3


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #

def normalize_name(name: str) -> str:
    """Lowercase, strip punctuation and corporate suffixes (inc, ltd, corp, llc), collapse spaces.
    "Figma Inc." and "Figma" must both give "figma"."""
    s = str(name or "").lower().replace("&", " and ")
    s = re.sub(r"[^\w\s]", " ", s)          # "Figma, Inc." -> "figma  inc "
    s = " ".join(s.split())
    stripped = " ".join(_SUFFIX_RE.sub(" ", s).split())
    return stripped or s                     # never reduce a name like "Co" to ""


def _contains_name(needle: str, haystack: str) -> bool:
    """Whole-word match of a normalized name inside normalized text."""
    if len(needle) < _MIN_NAME_LEN:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


# --------------------------------------------------------------------------- #
# Entity helpers
# --------------------------------------------------------------------------- #

def _attrs(e: Entity) -> dict:
    a = getattr(e, "attributes", None)
    if a is None:
        a = {}
        e.attributes = a
    return a


def _etype(e: Entity) -> str:
    return str(getattr(e, "type", "")).lower()


def _is_canonical_id(entity_id: str) -> bool:
    """CRM record IDs use ACC-, CON-, OPP-, EM-, and MT- prefixes; EXT:/INT:/LLM: are temporary."""
    return ":" not in entity_id


def _rank(e: Entity) -> tuple:
    """Lower sorts first = better canonical choice."""
    eid = e.entity_id
    if _is_canonical_id(eid):
        tier = 0
    elif eid.startswith(("EXT:", "INT:")):
        tier = 1
    else:
        tier = 2
    return (tier, eid)


def _has_field(obj: Any, name: str) -> bool:
    if dataclasses.is_dataclass(obj):
        return name in {f.name for f in dataclasses.fields(obj)}
    return hasattr(obj, name)


def _aliases(e: Entity) -> list[str]:
    if _has_field(e, "aliases") and isinstance(getattr(e, "aliases", None), list):
        return e.aliases
    return _attrs(e).setdefault("aliases", [])


def _merged_ids(e: Entity) -> list[str]:
    return _attrs(e).setdefault("merged_ids", [])


# --------------------------------------------------------------------------- #
# Union-find
# --------------------------------------------------------------------------- #

class _DSU:
    def __init__(self, ids: Iterable[str]):
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for i in self.parent:
            out.setdefault(self.find(i), []).append(i)
        return out


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #

def _conflict(a: Entity, b: Entity) -> bool:
    """True when two entities clearly are NOT the same thing, whatever their names say."""
    aa, ba = _attrs(a), _attrs(b)
    t = _etype(a)
    # Two CRM rows are distinct by definition (the CRM is the source of truth).
    if _is_canonical_id(a.entity_id) and _is_canonical_id(b.entity_id):
        return True
    if t == "contact":
        if aa.get("email") and ba.get("email") and aa["email"] != ba["email"]:
            return True
        if aa.get("internal") != ba.get("internal") and (aa.get("internal") or ba.get("internal")):
            return True
    if t == "account":
        if aa.get("domain") and ba.get("domain") and aa["domain"] != ba["domain"]:
            return True
    if t == "opportunity":
        # An LLM opportunity "for company X" must not merge into another company's opportunity.
        acc_a, acc_b = aa.get("account_id"), ba.get("account_id")
        if acc_a and acc_b and acc_a != acc_b:
            return True
    return False


def resolve_entities(entities: list[Entity]) -> list[Entity]:
    """Merge duplicates and return canonical entities.

    Match order: (1) exact email, (2) exact domain for accounts, (3) rapidfuzz name similarity
    >= settings.FUZZY_MATCH_THRESHOLD within the same type. Canonical CRM ids win over temporary
    ids; merged names go into `aliases` (the Entity field if it has one, else attributes["aliases"]),
    merged ids into attributes["merged_ids"].

    Also links outsiders to accounts without merging them: an EXT: contact whose email domain
    matches an account domain gets attributes account_id + matched_by="domain". Input entities
    are not modified.
    """
    ents = [copy.deepcopy(e) for e in entities]
    # Same id twice in the input -> treat as one.
    by_id: dict[str, Entity] = {}
    for e in ents:
        if e.entity_id in by_id:
            _absorb(by_id[e.entity_id], e)
        else:
            by_id[e.entity_id] = e
    ents = list(by_id.values())
    dsu = _DSU(by_id)

    def try_union(a: Entity, b: Entity) -> bool:
        ra, rb = by_id[dsu.find(a.entity_id)], by_id[dsu.find(b.entity_id)]
        if ra.entity_id == rb.entity_id:
            return True
        # Check the conflict between the two groups' best members (their canonical heads).
        if _conflict(ra, rb):
            return False
        keep, drop = sorted((ra, rb), key=_rank)
        dsu.parent[drop.entity_id] = keep.entity_id
        # Pull attributes up so later conflict checks see the merged group.
        for k, v in _attrs(drop).items():
            if _attrs(keep).get(k) in (None, "") and k not in ("aliases", "merged_ids"):
                _attrs(keep)[k] = v
        return True

    # (1) exact email (contacts). Several CRM contacts sharing an email stay separate.
    by_email: dict[str, list[Entity]] = {}
    for e in ents:
        email = _attrs(e).get("email")
        if _etype(e) == "contact" and email:
            by_email.setdefault(str(email).lower(), []).append(e)
    for group in by_email.values():
        group.sort(key=_rank)
        for other in group[1:]:
            try_union(group[0], other)

    # (2) exact domain (accounts)
    by_domain: dict[str, list[Entity]] = {}
    for e in ents:
        dom = _attrs(e).get("domain")
        if _etype(e) == "account" and dom:
            by_domain.setdefault(str(dom).lower(), []).append(e)
    for group in by_domain.values():
        group.sort(key=_rank)
        for other in group[1:]:
            try_union(group[0], other)

    # Resolve LLM opportunities' "company" to an account so opportunity matching stays within one account.
    account_heads = [e for e in ents if _etype(e) == "account" and _is_canonical_id(e.entity_id)]
    for e in ents:
        if _etype(e) == "opportunity" and not _attrs(e).get("account_id") and _attrs(e).get("company"):
            acc = _match_account_name(_attrs(e)["company"], account_heads)
            if acc:
                _attrs(e)["account_id"] = acc

    # (3) fuzzy name within the same type. Only a temporary entity can be merged away.
    by_type: dict[str, list[Entity]] = {}
    for e in ents:
        if _etype(e) in ("account", "contact", "opportunity"):
            by_type.setdefault(_etype(e), []).append(e)
    for etype, group in by_type.items():
        group.sort(key=_rank)
        for i, temp in enumerate(group):
            if _is_canonical_id(temp.entity_id):
                continue
            n_temp = normalize_name(temp.name)
            if len(n_temp) < _MIN_NAME_LEN or "@" in str(temp.name):
                continue
            # A one-word person name ("John") is too ambiguous to fuzzy-merge.
            if etype == "contact" and len(n_temp.split()) < 2:
                continue
            best, best_key = None, None
            for cand in group:
                if cand is temp or dsu.find(cand.entity_id) == dsu.find(temp.entity_id):
                    continue
                names = {normalize_name(n) for n in [cand.name, *_aliases(cand)] if n}
                names.discard("")
                if not names:
                    continue
                score = max(100.0 if n == n_temp else _ratio(n_temp, n) for n in names)
                if score < FUZZY_THRESHOLD:
                    continue
                if _conflict(by_id[dsu.find(cand.entity_id)], by_id[dsu.find(temp.entity_id)]):
                    continue
                key = (-score, _rank(cand))  # highest score, then CRM ids first
                if best_key is None or key < best_key:
                    best, best_key = cand, key
            if best is not None:
                try_union(best, temp)

    # Build canonical entities.
    out: list[Entity] = []
    for head_id, members in dsu.groups().items():
        members_sorted = sorted((by_id[m] for m in members), key=_rank)
        head = members_sorted[0]
        for other in members_sorted[1:]:
            _absorb(head, other)
        out.append(head)

    # Outsiders at a known domain: link to the account (they stay their own contact entity).
    account_by_domain = {}
    for e in out:
        if _etype(e) == "account" and _attrs(e).get("domain"):
            account_by_domain.setdefault(_attrs(e)["domain"], e.entity_id)
    for e in out:
        a = _attrs(e)
        if _etype(e) != "contact" or a.get("internal"):
            continue
        if _is_canonical_id(e.entity_id):
            a.setdefault("matched_by", "crm")
            a["unresolved"] = False
            continue
        if a.get("account_id"):
            a["unresolved"] = False
            a.setdefault("matched_by", "email")
            continue
        acc = account_by_domain.get(a.get("domain") or _domain_of(a.get("email")))
        if acc:
            a["account_id"] = acc
            a["matched_by"] = "domain"
            a["unresolved"] = False
        else:
            a["unresolved"] = True

    out.sort(key=lambda e: (_etype(e), _rank(e)))
    merged = len(by_id) - len(out)
    logger.info("resolve_entities: %d in, %d out (%d merged)", len(by_id), len(out), merged)
    return out


def _absorb(keep: Entity, drop: Entity) -> None:
    """Fold `drop` into `keep`: fill missing attributes, collect names and ids."""
    ka, da = _attrs(keep), _attrs(drop)
    for k, v in da.items():
        if k in ("aliases", "merged_ids"):
            continue
        if k == "seen_in":
            seen = ka.get("seen_in")
            seen = seen if isinstance(seen, list) else ([seen] if seen else [])
            for s in (v if isinstance(v, list) else [v]):
                if s and s not in seen:
                    seen.append(s)
            ka["seen_in"] = seen
        elif ka.get(k) in (None, ""):
            ka[k] = v
    aliases = _aliases(keep)
    for name in [drop.name, *_aliases(drop)]:
        if name and name != keep.name and name not in aliases and "@" not in str(name):
            aliases.append(name)
    ids = _merged_ids(keep)
    for i in [drop.entity_id, *_merged_ids(drop)]:
        if i != keep.entity_id and i not in ids:
            ids.append(i)


def resolve_relations(relations: list[Relation], entities: list[Entity]) -> list[Relation]:
    """Remap relation endpoints to canonical ids, drop self-loops and duplicates, and add
    contact -works_at-> account for outsiders linked to an account by domain."""
    id_map = _id_map(entities)
    out: list[Relation] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    def add(f: str, t: str, rt: str, source_file: str = "", source_record_id: str = "") -> None:
        key = (f, t, rt, source_file, source_record_id)
        if f != t and key not in seen:
            seen.add(key)
            out.append(Relation(
                from_id=f,
                to_id=t,
                relation_type=rt,
                source_file=source_file,
                source_record_id=source_record_id,
            ))

    for r in relations:
        add(
            id_map.get(r.from_id, r.from_id),
            id_map.get(r.to_id, r.to_id),
            r.relation_type,
            r.source_file,
            r.source_record_id,
        )
    for e in entities:
        a = _attrs(e)
        if _etype(e) == "contact" and not _is_canonical_id(e.entity_id) and a.get("account_id"):
            add(e.entity_id, a["account_id"], "works_at")
    return out


def _id_map(entities: list[Entity]) -> dict[str, str]:
    m: dict[str, str] = {}
    for e in entities:
        m[e.entity_id] = e.entity_id
        for old in _attrs(e).get("merged_ids", []) or []:
            m[old] = e.entity_id
    return m


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #

def build_entity_index(entities: list[Entity]) -> dict:
    """Build lookup dicts for fast linking: {"by_email": {...}, "by_domain": {...}, "by_name": {...}}.

    Keys:
        by_id            entity_id -> Entity
        id_map           any old/merged id -> canonical id
        by_email         email -> contact id (CRM contact preferred)
        by_domain        domain -> account id (internal domains excluded)
        by_name          normalized name/alias -> [entity ids]
        contact_account  contact id -> account id
        accounts         [(account id, [normalized name + aliases])]
        opportunities_by_account account id -> [opportunity Entity]
    """
    index: dict[str, Any] = {
        "by_id": {}, "id_map": _id_map(entities), "by_email": {}, "by_domain": {},
        "by_name": {}, "contact_account": {}, "accounts": [], "opportunities_by_account": {},
    }
    for e in sorted(entities, key=_rank):
        a = _attrs(e)
        t = _etype(e)
        index["by_id"][e.entity_id] = e

        names = {normalize_name(n) for n in [e.name, *_aliases(e)] if n and "@" not in str(n)}
        names.discard("")
        for n in names:
            index["by_name"].setdefault(n, [])
            if e.entity_id not in index["by_name"][n]:
                index["by_name"][n].append(e.entity_id)

        if t == "contact":
            if a.get("email"):
                index["by_email"].setdefault(str(a["email"]).lower(), e.entity_id)
            if a.get("account_id"):
                index["contact_account"][e.entity_id] = a["account_id"]
        elif t == "account":
            if a.get("domain") and not _is_internal(f"x@{a['domain']}"):
                index["by_domain"].setdefault(str(a["domain"]).lower(), e.entity_id)
            if _is_canonical_id(e.entity_id):
                index["accounts"].append((e.entity_id, sorted(names, key=len, reverse=True)))
        elif t == "opportunity" and _is_canonical_id(e.entity_id) and a.get("account_id"):
            index["opportunities_by_account"].setdefault(a["account_id"], []).append(e)
    return index


# --------------------------------------------------------------------------- #
# Linking
# --------------------------------------------------------------------------- #

def _parse_dt(val: Any, end_of_day: bool = False) -> Optional[datetime]:
    if val in (None, ""):
        return None
    try:
        if isinstance(val, datetime):
            dt = val
        elif isinstance(val, date):
            dt = datetime(val.year, val.month, val.day)
            if end_of_day:
                dt += timedelta(days=1, seconds=-1)
        else:
            s = str(val).strip()
            if s.endswith(("Z", "z")):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if len(s) == 10 and end_of_day:
                dt += timedelta(days=1, seconds=-1)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def _match_account_name(text: str, accounts: Any) -> Optional[str]:
    """Best account whose (normalized) name or alias appears in `text`.

    `accounts` is index["accounts"] or a list of account Entities. Exact whole-word match
    first; then a fuzzy partial match >= threshold (catches small typos). Longest name wins,
    and a tie between two different accounts returns None rather than guessing.
    """
    if not text:
        return None
    if accounts and not isinstance(accounts[0], tuple):
        accounts = [(e.entity_id, [normalize_name(n) for n in [e.name, *_aliases(e)] if n])
                    for e in accounts]
    norm_text = normalize_name(text)
    if not norm_text:
        return None

    exact = [(len(n), acc) for acc, names in accounts for n in names if _contains_name(n, norm_text)]
    if exact:
        exact.sort(reverse=True)
        top = [acc for length, acc in exact if length == exact[0][0]]
        return top[0] if len(set(top)) == 1 else None

    fuzzy: list[tuple[float, str]] = []
    for acc, names in accounts:
        for n in names:
            if len(n) >= 4:  # short names fuzzy-match far too much
                score = _partial(n, norm_text)
                if score >= FUZZY_THRESHOLD:
                    fuzzy.append((score, acc))
    if fuzzy:
        fuzzy.sort(reverse=True)
        top = [acc for s, acc in fuzzy if s == fuzzy[0][0]]
        return top[0] if len(set(top)) == 1 else None
    return None


def _record_id(record: RawRecord, data: dict, rtype: str) -> Optional[str]:
    key = "email_id" if rtype == "email" else "meeting_id"
    val = data.get(key) or getattr(record, "record_id", None)
    return str(val) if val else None


def _pick_by_window(opportunities: list[Entity], ts: Optional[datetime]) -> Optional[str]:
    """Opportunity whose [created_date, close_date] contains ts; failing that, within the grace
    period after close. Several matches -> the one closing soonest after ts."""
    if ts is None or not opportunities:
        return None
    for grace in (0, OPPORTUNITY_GRACE_DAYS):
        hits: list[tuple[datetime, str]] = []
        for d in opportunities:
            a = _attrs(d)
            start = _parse_dt(a.get("created_date"))
            end = _parse_dt(a.get("close_date"), end_of_day=True)
            if start is None and end is None:
                continue
            if start and ts < start:
                continue
            if end and ts > end + timedelta(days=grace):
                continue
            hits.append((end or datetime.max.replace(tzinfo=timezone.utc), d.entity_id))
        if hits:
            hits.sort()
            return hits[0][1]
        if OPPORTUNITY_GRACE_DAYS == 0:
            break
    return None


def _pick_opportunity(account_id: str, text: str, ts: Optional[datetime], index: dict) -> Optional[str]:
    opportunities = index["opportunities_by_account"].get(account_id, [])
    if not opportunities:
        return None
    norm_text = normalize_name(text)
    mentioned: list[tuple[int, Entity]] = []
    for d in opportunities:
        for n in {normalize_name(x) for x in [d.name, *_aliases(d)] if x}:
            if _contains_name(n, norm_text):
                mentioned.append((len(n), d))
                break
    if mentioned:
        longest = max(length for length, _ in mentioned)
        top = [d for length, d in mentioned if length == longest]
        if len(top) == 1:
            return top[0].entity_id
        return _pick_by_window(top, ts) or None  # same name twice: let the dates decide
    return _pick_by_window(opportunities, ts)


def link_record_to_entities(record: RawRecord, index: dict) -> tuple[Optional[str], Optional[str]]:
    """Return (account_id, opportunity_id) for an email or meeting record.

    account: from participant emails (contact match -> account), else participant domain match,
    else a fuzzy name match in subject/title. opportunity: among that account's opportunities, prefer one whose
    name is mentioned in the text; otherwise the opportunity whose open period contains the record's
    timestamp; otherwise None.

    Internal participants (users.json / INTERNAL_DOMAINS) are ignored for the account vote.
    When outsiders from several accounts take part, the one with the most votes wins (the email
    sender counts extra); an exact tie falls through to the name match.
    """
    data = _data(record)
    rtype = _record_type(record, data)
    if rtype not in ("email", "meeting"):
        return None, None

    # (1) + (2): participant votes.
    votes: dict[str, float] = {}
    for role, email, _name in _participants(rtype, data):
        if _is_internal(email):
            continue
        weight = 1.5 if role == "from" else 1.0
        contact = index["by_email"].get(email)
        acc = index["contact_account"].get(contact) if contact else None
        if acc:
            votes[acc] = votes.get(acc, 0) + 2 * weight      # known contact: strongest
            continue
        acc = index["by_domain"].get(_domain_of(email) or "")
        if acc:
            votes[acc] = votes.get(acc, 0) + 1 * weight      # known domain
    account_id: Optional[str] = None
    if votes:
        best = max(votes.values())
        top = [a for a, v in votes.items() if v == best]
        if len(top) == 1:
            account_id = top[0]

    # (3): name in subject / title, then (last resort) anywhere in the text.
    head = str(data.get("subject") or data.get("title") or "")
    text = _free_text(rtype, data)
    if account_id is None:
        account_id = _match_account_name(head, index["accounts"])
    if account_id is None and votes:
        # Tie between participant accounts: let the subject/body break it.
        tied = {a for a, v in votes.items() if v == max(votes.values())}
        named = _match_account_name(text, [x for x in index["accounts"] if x[0] in tied])
        account_id = named
    if account_id is None:
        account_id = _match_account_name(text, index["accounts"])
    if account_id is None:
        return None, None

    ts = _parse_dt(data.get("sent_at") or data.get("start_time") or data.get("date")
                   or data.get("timestamp"))
    return account_id, _pick_opportunity(account_id, text, ts, index)


def link_all(records: list[RawRecord], index: dict) -> dict[str, tuple[Optional[str], Optional[str]]]:
    """{record_id: (account_id, opportunity_id)} for every email and meeting, ready for
    sql_store.upsert_records(links=...) and link_unstructured_to_entities."""
    links: dict[str, tuple[Optional[str], Optional[str]]] = {}
    unlinked = 0
    for rec in records:
        data = _data(rec)
        rtype = _record_type(rec, data)
        if rtype not in ("email", "meeting"):
            continue
        rid = _record_id(rec, data, rtype)
        if not rid:
            continue
        links[rid] = link_record_to_entities(rec, index)
        if links[rid][0] is None:
            unlinked += 1
    if unlinked:
        logger.info("link_all: %d of %d records have no account", unlinked, len(links))
    return links


def _chunk_record_id(chunk: Chunk, links: dict) -> Optional[str]:
    meta = getattr(chunk, "metadata", None) or {}
    for val in (meta.get("source_record_id"), getattr(chunk, "source_record_id", None),
                meta.get("email_id"), meta.get("meeting_id")):
        if val and str(val) in links:
            return str(val)
    cid = str(getattr(chunk, "chunk_id", "") or "")
    # Fallback: chunk ids like "EM-0001#0" or "MT-0001::summary".
    head = re.split(r"[#:|/]", cid, maxsplit=1)[0]
    if head in links:
        return head
    matches = [k for k in links if cid.startswith(k)]
    return max(matches, key=len) if matches else None


def link_unstructured_to_entities(chunks: list[Chunk], links: dict[str, tuple[Optional[str], Optional[str]]]) -> list[Chunk]:
    """Fill account_id / opportunity_id on each chunk using links keyed by source_record_id. Returns the chunks.

    A link value of None never overwrites an id the chunk already has.
    """
    for ch in chunks:
        rid = _chunk_record_id(ch, links)
        if rid is None:
            continue
        acc, opportunity = links[rid]
        if acc is not None:
            ch.account_id = acc
        if opportunity is not None:
            ch.opportunity_id = opportunity
        meta = getattr(ch, "metadata", None)
        if isinstance(meta, dict):
            meta.setdefault("source_record_id", rid)
    return chunks