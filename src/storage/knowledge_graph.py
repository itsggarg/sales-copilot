"""Knowledge graph (NetworkX) over resolved entities. Persisted as JSON.

Nodes: one per resolved entity, with attributes type, name, aliases, attributes.
Edges: one per relation (a MultiDiGraph keyed by relation_type, so an email can be both
"about" and "mentions" the same account).

Traversals treat the graph as undirected but never pass *through* an internal user
(INT: nodes). Alice is on nearly every email; walking through her would connect every
account to every other one and leak ids into access-scoped queries.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from functools import lru_cache
from typing import Any, Optional

import networkx as nx

import settings
from schemas import Entity, Relation
from src.storage.entity_resolver import FUZZY_THRESHOLD, _ratio, normalize_name
from src.utils.logger import get_logger

logger = get_logger(__name__)

_G: Optional[nx.MultiDiGraph] = None
_name_index: Optional[dict] = None
_load_attempted = False
_loaded_file_signature: Optional[tuple[int, int]] = None
_graph_version = 0

_SEARCHABLE_TYPES = ("account", "contact", "opportunity")
_TYPE_ALIASES = {
    "account": "account", "accounts": "account", "company": "account",
    "contact": "contact", "contacts": "contact", "person": "contact", "people": "contact",
    "opportunity": "opportunity", "opportunities": "opportunity",
    "email": "email", "emails": "email",
    "meeting": "meeting", "meetings": "meeting",
}
_MAX_NEIGHBORHOOD_NODES = int(getattr(settings, "GRAPH_MAX_NODES", 200))
_VISUALIZATION_ATTRIBUTES = {
    "account": ("domain", "industry", "owner_user_id"),
    "contact": ("email", "domain", "title", "account_id", "is_primary"),
    "opportunity": (
        "account_id", "stage", "amount", "currency", "loss_reason",
        "created_date", "close_date", "last_modified",
    ),
    "email": ("sent_at", "from_email"),
    "meeting": ("start_time", "end_time", "source_tool"),
}


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #

def _graph_path() -> Path:
    raw = getattr(settings, "GRAPH_PATH", None)
    if not raw:
        raw = Path(getattr(settings, "STORE_DIR", None) or "data/store") / "graph.json"
    return Path(raw)


def _file_signature() -> Optional[tuple[int, int]]:
    try:
        stat = _graph_path().stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _graph() -> Optional[nx.MultiDiGraph]:
    """The current graph, reloading when another process replaces graph.json."""
    global _load_attempted
    signature = _file_signature()
    if signature != _loaded_file_signature:
        _load_attempted = True
        if signature is None:
            if _G is None:
                logger.warning("No knowledge graph at %s; run `python main.py refresh` first.",
                               _graph_path())
            _set_graph(nx.MultiDiGraph())
        elif not load_graph():
            logger.warning("Could not load knowledge graph at %s.", _graph_path())
    return _G


def _set_graph(g: nx.MultiDiGraph) -> None:
    global _G, _name_index, _load_attempted, _loaded_file_signature, _graph_version
    _G, _name_index, _load_attempted = g, None, True
    _loaded_file_signature = _file_signature()
    _graph_version += 1
    _find_entities_cached.cache_clear()


def _attrs(e: Entity) -> dict:
    return dict(getattr(e, "attributes", None) or {})


def _aliases_of(e: Entity) -> list[str]:
    if dataclasses.is_dataclass(e) and "aliases" in {f.name for f in dataclasses.fields(e)}:
        vals = getattr(e, "aliases") or []
    else:
        vals = _attrs(e).get("aliases") or []
    return [str(v) for v in vals if v]


def _is_internal_node(g: nx.MultiDiGraph, node: str) -> bool:
    return node.startswith("INT:") or bool(g.nodes[node].get("attributes", {}).get("internal"))


def _canonical(g: nx.MultiDiGraph, entity_id: str) -> Optional[str]:
    if entity_id in g:
        return entity_id
    return g.graph.get("id_map", {}).get(entity_id)


def _bfs(g: nx.MultiDiGraph, start: str, depth: int, max_nodes: Optional[int] = None) -> dict[str, int]:
    """{node: distance} within `depth` hops, ignoring direction; internal users are
    reachable but never expanded."""
    dist = {start: 0}
    frontier = [start]
    for d in range(1, depth + 1):
        nxt: list[str] = []
        for node in frontier:
            if node != start and _is_internal_node(g, node):
                continue
            for nb in sorted(set(g.successors(node)) | set(g.predecessors(node))):
                if nb not in dist:
                    dist[nb] = d
                    nxt.append(nb)
                    if max_nodes and len(dist) >= max_nodes:
                        return dist
        frontier = nxt
    return dist


def _node_dict(g: nx.MultiDiGraph, node: str) -> dict:
    data = g.nodes[node]
    return {"entity_id": node, "type": data.get("type"), "name": data.get("name"),
            "aliases": list(data.get("aliases", [])), "attributes": dict(data.get("attributes", {}))}


# --------------------------------------------------------------------------- #
# Build / persist
# --------------------------------------------------------------------------- #

def build_graph(
    entities: list[Entity],
    relations: list[Relation],
    links: Optional[dict[str, tuple[Optional[str], Optional[str]]]] = None,
) -> None:
    """Create the in-memory graph (nodes = entities, edges = relations) and store it in a module-level
    variable. Edges with unknown endpoints are skipped and logged.

    links: optional {record_id: (account_id, opportunity_id)} from entity_resolver.link_all. Adds
    email/meeting -about-> account/opportunity edges the extractor could not see (e.g. an opportunity picked
    by date window rather than by name), so the graph agrees with SQL and the vector store.
    """
    g = nx.MultiDiGraph()
    id_map: dict[str, str] = {}

    for e in entities:
        eid = str(e.entity_id)
        attrs = _attrs(e)
        aliases = _aliases_of(e)
        attrs.pop("aliases", None)
        if eid in g:  # duplicate id: fill gaps rather than overwrite
            node = g.nodes[eid]
            for k, v in attrs.items():
                node["attributes"].setdefault(k, v)
            node["aliases"] = sorted(set(node["aliases"]) | set(aliases))
        else:
            g.add_node(eid, type=str(getattr(e, "type", "")).lower(),
                       name=getattr(e, "name", None) or eid,
                       aliases=sorted(set(aliases)), attributes=attrs)
        for old in attrs.get("merged_ids", []) or []:
            id_map[str(old)] = eid
    g.graph["id_map"] = id_map

    skipped: list[tuple[str, str, str]] = []
    for r in relations:
        src = id_map.get(r.from_id, r.from_id)
        dst = id_map.get(r.to_id, r.to_id)
        if src not in g or dst not in g:
            skipped.append((r.from_id, r.relation_type, r.to_id))
            continue
        if src == dst or g.has_edge(src, dst, key=r.relation_type):
            continue
        g.add_edge(src, dst, key=r.relation_type, relation_type=r.relation_type)

    for rec_id, (acc, opportunity) in (links or {}).items():
        for target in (acc, opportunity):
            target = id_map.get(target, target) if target else None
            if target and rec_id in g and target in g and not g.has_edge(rec_id, target, key="about"):
                g.add_edge(rec_id, target, key="about", relation_type="about")

    if skipped:
        logger.warning("build_graph: skipped %d edges with unknown endpoints, e.g. %s",
                       len(skipped), skipped[:3])
    g.graph["built_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    _set_graph(g)
    logger.info("build_graph: %d nodes, %d edges", g.number_of_nodes(), g.number_of_edges())


def save_graph() -> None:
    """Serialise the current graph to settings.GRAPH_PATH (node-link JSON).

    Written to a temp file and renamed, so a crash never leaves a half-written graph.
    The format is written by hand (not nx.node_link_data) because NetworkX renamed that
    function's arguments in 3.4, and this keeps the file stable across versions.
    """
    if _G is None:
        raise RuntimeError("No graph in memory; call build_graph() first.")
    payload = {
        "directed": True,
        "multigraph": True,
        "graph": dict(_G.graph),
        "nodes": [{"id": n, **data} for n, data in _G.nodes(data=True)],
        "edges": [{"source": u, "target": v, "key": k, "relation_type": d.get("relation_type", k)}
                  for u, v, k, d in _G.edges(keys=True, data=True)],
    }
    path = _graph_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".graph-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_graph() -> bool:
    """Load the graph from disk into memory. Returns False if the file does not exist."""
    path = _graph_path()
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Could not read graph at %s (%s); run `python main.py refresh --full`.",
                       path, exc)
        return False
    g = nx.MultiDiGraph()
    g.graph.update(payload.get("graph") or {})
    for node in payload.get("nodes", []):
        node = dict(node)
        nid = node.pop("id")
        node.setdefault("aliases", [])
        node.setdefault("attributes", {})
        g.add_node(nid, **node)
    for edge in payload.get("edges", payload.get("links", [])):
        rt = edge.get("relation_type") or edge.get("key")
        g.add_edge(edge["source"], edge["target"], key=rt, relation_type=rt)
    _set_graph(g)
    return True


def wipe_all() -> None:
    """Forget the in-memory graph and delete the file (used by `refresh --full`)."""
    _set_graph(nx.MultiDiGraph())
    _graph_path().unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Lookup
# --------------------------------------------------------------------------- #

def _build_name_index(g: nx.MultiDiGraph) -> dict:
    """Build exact-name and trigram-blocked fuzzy lookup indexes."""
    strong: dict[str, set[str]] = {}
    weak: dict[str, set[str]] = {}
    fuzzy: dict[int, dict[str, set[str]]] = {}
    for nid, data in g.nodes(data=True):
        if data.get("type") not in _SEARCHABLE_TYPES or _is_internal_node(g, nid):
            continue
        names = [data.get("name"), *data.get("aliases", []), nid]
        if data.get("type") == "account":
            names.append((data.get("attributes") or {}).get("domain"))
        for raw in names:
            if not raw or "@" in str(raw):
                continue
            key = normalize_name(raw)
            if len(key) >= 3:
                strong.setdefault(key, set()).add(nid)
            if len(key) >= 5:
                by_length = fuzzy.setdefault(len(key.split()), {})
                for index in range(len(key) - 2):
                    by_length.setdefault(key[index:index + 3], set()).add(key)
            if data.get("type") == "contact":
                parts = key.split()
                if len(parts) >= 2:
                    for p in (parts[0], parts[-1]):
                        if len(p) >= 3:
                            weak.setdefault(p, set()).add(nid)
    # A first name equal to an account or opportunity name is not a person mention.
    for k in list(weak):
        if k in strong:
            del weak[k]
    return {"strong": strong, "weak": weak, "fuzzy": fuzzy}


def _index() -> dict:
    global _name_index
    g = _graph()
    if g is None:
        return {"strong": {}, "weak": {}, "fuzzy": {}}
    if _name_index is None:
        _name_index = _build_name_index(g)
    return _name_index


def _spans(key: str, text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(rf"(?<!\w){re.escape(key)}(?!\w)", text)]


def _capitalised_in(word: str, original: str) -> bool:
    """True if `word` appears in the original text starting with a capital (Marcus, not marcus)."""
    return re.search(rf"(?<!\w){re.escape(word[0].upper())}{re.escape(word[1:])}(?!\w)",
                     original, flags=0) is not None or \
        re.search(rf"(?<!\w){re.escape(word.upper())}(?!\w)", original) is not None


def _find_entities_in_text(text: str) -> list[str]:
    """Uncached entity lookup; use :func:`find_entities_in_text` publicly.

    Matches names, aliases, explicit IDs and account domains (normalised, then fuzzy)
    so "Figma" resolves to ACC-001.
    Longest/most specific matches win; returns [] if nothing matches.

    Order of evidence:
      1. full names and aliases ("Figma", "Figma Inc", "John Doe", "Enterprise Q4");
      2. a contact's first or last name on its own ("Marcus"), only when written with a
         capital and when it points to exactly one contact;
      3. fuzzy matching of the remaining words against full names (typos like "Figmaa").
    Overlapping matches: the longest span wins. An opportunity name shared by several accounts
    ("Enterprise Q4") is narrowed to the opportunities of accounts also mentioned in the text.
    Internal users are never returned. Ids come back in order of first mention.
    """
    g = _graph()
    if g is None or not text or not text.strip():
        return []
    idx = _index()
    norm = normalize_name(text)
    if not norm:
        return []

    # (start, end, ids, priority) - priority 0 strong, 1 weak, 2 fuzzy
    cands: list[tuple[int, int, set[str], int]] = []
    for key, ids in idx["strong"].items():
        if key not in norm:
            continue
        for s, e in _spans(key, norm):
            cands.append((s, e, ids, 0))
    for key, ids in idx["weak"].items():
        if key in norm and len(ids) == 1 and _capitalised_in(key, text):
            for s, e in _spans(key, norm):
                cands.append((s, e, ids, 1))

    # Longest span first, then stronger evidence; greedily keep non-overlapping spans.
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[3], c[0]))
    taken: list[tuple[int, int]] = []
    hits: list[tuple[int, set[str]]] = []
    for s, e, ids, _p in cands:
        if any(s < te and ts < e for ts, te in taken):
            continue
        taken.append((s, e))
        hits.append((s, ids))

    # Fuzzy pass: trigram blocking avoids comparing every key with every window.
    words = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", norm)]
    for n, trigram_index in idx["fuzzy"].items():
        for i in range(len(words) - n + 1):
            s, e = words[i][0], words[i + n - 1][1]
            if any(s < te and ts < e for ts, te in taken):
                continue
            window = norm[s:e]
            trigrams = {window[j:j + 3] for j in range(len(window) - 2)}
            candidate_keys: set[str] = set()
            for trigram in trigrams:
                candidate_keys.update(trigram_index.get(trigram, ()))
            for key in candidate_keys:
                # Similar strings cannot differ arbitrarily in length.
                if abs(len(window) - len(key)) > max(2, len(key) // 5):
                    continue
                if _ratio(window, key) >= FUZZY_THRESHOLD:
                    taken.append((s, e))
                    hits.append((s, idx["strong"][key]))

    hits.sort(key=lambda h: h[0])
    mentioned_accounts = {i for _, ids in hits for i in ids if g.nodes[i].get("type") == "account"}

    out: list[str] = []
    for _s, ids in hits:
        chosen = set(ids)
        opportunities = {i for i in chosen if g.nodes[i].get("type") == "opportunity"}
        if len(opportunities) > 1 and mentioned_accounts:
            narrowed = {d for d in opportunities
                        if g.nodes[d].get("attributes", {}).get("account_id") in mentioned_accounts}
            if narrowed:
                chosen = (chosen - opportunities) | narrowed
        for i in sorted(chosen):
            if i not in out:
                out.append(i)
    return out


@lru_cache(maxsize=512)
def _find_entities_cached(version: int, text: str) -> tuple[str, ...]:
    del version  # part of the key: a rebuilt graph must never reuse old matches
    return tuple(_find_entities_in_text(text))


def find_entities_in_text(text: str) -> list[str]:
    """Return ontology entity IDs mentioned in text, with per-graph-version caching."""
    if not text or not text.strip() or _graph() is None:
        return []
    return list(_find_entities_cached(_graph_version, text))


# --------------------------------------------------------------------------- #
# Traversal
# --------------------------------------------------------------------------- #

def get_neighborhood(entity_id: str, depth: int = 2) -> dict:
    """Return the subgraph around an entity as {"nodes": [Entity-like dicts], "edges": [Relation-like dicts]}.

    Capped at settings.GRAPH_MAX_NODES (default 200) nodes, nearest first.
    Unknown id -> {"nodes": [], "edges": []}.
    """
    g = _graph()
    start = _canonical(g, entity_id) if g is not None else None
    if start is None:
        return {"nodes": [], "edges": []}
    dist = _bfs(g, start, max(0, depth), _MAX_NEIGHBORHOOD_NODES)
    nodes = sorted(dist, key=lambda n: (dist[n], n))
    keep = set(nodes)
    edges = [{"from_id": u, "to_id": v, "relation_type": k}
             for u, v, k in g.edges(keys=True) if u in keep and v in keep]
    return {"nodes": [_node_dict(g, n) for n in nodes], "edges": edges}


def get_visualization(allowed_account_ids: list[str]) -> dict[str, Any]:
    """Return a display-safe graph limited to a user's allowed accounts.

    Communications must resolve to an allowed account or opportunity. Contacts
    are leaves during restricted traversal, so a shared participant cannot become
    a bridge to communications owned only by a denied account. Raw bookkeeping
    attributes are never exposed by this display endpoint.
    """
    g = _graph()
    if g is None:
        return {"nodes": [], "edges": [], "built_at": None, "version": "empty"}

    unrestricted = "*" in (allowed_account_ids or [])
    if unrestricted:
        keep = set(g.nodes)
    else:
        allowed = {str(account_id) for account_id in (allowed_account_ids or [])}

        def account_owners(node: str) -> set[str]:
            """Resolve ownership without treating mentions/participants as ownership."""
            data = g.nodes[node]
            attributes = data.get("attributes") or {}
            explicit_account = attributes.get("account_id")
            if explicit_account:
                return {str(explicit_account)}
            opportunity_id = attributes.get("opportunity_id")
            if opportunity_id in g:
                opportunity_account = (g.nodes[opportunity_id].get("attributes") or {}).get("account_id")
                if opportunity_account:
                    return {str(opportunity_account)}

            owners: set[str] = set()
            for source, _target, relation in g.in_edges(node, keys=True):
                if relation not in {"about", "belongs_to", "works_at"}:
                    continue
                if g.nodes[source].get("type") == "account":
                    owners.add(source)
                elif g.nodes[source].get("type") == "opportunity":
                    account_id = (g.nodes[source].get("attributes") or {}).get("account_id")
                    if account_id:
                        owners.add(str(account_id))
            for source, target, relation in g.out_edges(node, keys=True):
                if relation not in {"about", "belongs_to", "works_at"}:
                    continue
                if g.nodes[target].get("type") == "account":
                    owners.add(target)
                elif g.nodes[target].get("type") == "opportunity":
                    account_id = (g.nodes[target].get("attributes") or {}).get("account_id")
                    if account_id:
                        owners.add(str(account_id))
            return owners

        keep = {node for node in allowed if node in g and g.nodes[node].get("type") == "account"}
        frontier = set(keep)
        for depth in range(2):
            next_frontier: set[str] = set()
            for node in frontier:
                node_type = g.nodes[node].get("type")
                if _is_internal_node(g, node) or (depth > 0 and node_type == "contact"):
                    continue
                neighbors = set(g.successors(node)) | set(g.predecessors(node))
                for neighbor in sorted(neighbors - keep):
                    data = g.nodes[neighbor]
                    node_type = data.get("type")
                    if node_type == "account":
                        continue
                    owners = account_owners(neighbor)
                    if owners:
                        if not owners.intersection(allowed):
                            continue
                    elif node_type in {"email", "meeting"}:
                        # Participant links alone do not establish communication ownership.
                        continue
                    elif node_type != "contact":
                        continue
                    next_frontier.add(neighbor)
            keep.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break

    order = {"account": 0, "opportunity": 1, "contact": 2, "meeting": 3, "email": 4}
    nodes = sorted(keep, key=lambda node: (order.get(g.nodes[node].get("type"), 9), node))
    edges = [
        {"source": source, "target": target, "relation": relation}
        for source, target, relation in g.edges(keys=True)
        if source in keep and target in keep
    ]
    signature = _file_signature()
    version = f"{signature[0]}-{signature[1]}" if signature else "memory"
    return {
        "nodes": [
            {
                "id": node,
                "type": g.nodes[node].get("type") or "entity",
                "name": g.nodes[node].get("name") or node,
                "aliases": list(g.nodes[node].get("aliases", [])),
                "attributes": {
                    key: value
                    for key in _VISUALIZATION_ATTRIBUTES.get(g.nodes[node].get("type"), ())
                    if (value := (g.nodes[node].get("attributes") or {}).get(key)) is not None
                },
            }
            for node in nodes
        ],
        "edges": edges,
        "built_at": g.graph.get("built_at"),
        "version": version,
    }


def get_related_ids(entity_id: str, entity_type: str) -> list[str]:
    """Return ids of all entities of `entity_type` connected to `entity_id` (any depth <= 2).
    Used to scope SQL and vector queries (e.g. all opportunity ids for an account).

    The entity itself and internal users are not included. Accepts plurals ("opportunities"). Sorted.
    """
    g = _graph()
    start = _canonical(g, entity_id) if g is not None else None
    if start is None:
        return []
    want = _TYPE_ALIASES.get(str(entity_type).strip().lower(), str(entity_type).strip().lower())
    dist = _bfs(g, start, 2)
    return sorted(n for n in dist if n != start and g.nodes[n].get("type") == want
                  and not _is_internal_node(g, n))


# --------------------------------------------------------------------------- #
# Description
# --------------------------------------------------------------------------- #

def _short_date(val: Any) -> Optional[str]:
    return str(val)[:10] if val else None


def _money(val: Any, currency: Any) -> Optional[str]:
    try:
        amount = float(str(val).replace(",", ""))
    except (TypeError, ValueError):
        return None
    text = f"{amount:,.0f}" if amount == int(amount) else f"{amount:,.2f}"
    return f"{text} {currency or 'USD'}"


def _label(g: nx.MultiDiGraph, node: str) -> str:
    d = g.nodes[node]
    t, name, a = d.get("type"), d.get("name") or node, d.get("attributes", {})
    if t == "account":
        return f"account {name} ({node})"
    if t == "opportunity":
        return f"opportunity '{name}' ({node})"
    if t == "email":
        when = _short_date(a.get("sent_at"))
        return f"email '{name}' ({node}{', ' + when if when else ''})"
    if t == "meeting":
        when = _short_date(a.get("start_time"))
        return f"meeting '{name}' ({node}{', ' + when if when else ''})"
    if t == "contact":
        if node.startswith("INT:"):
            return f"{name} (internal)"
        if node.startswith("EXT:"):
            email = a.get("email") or node[4:]
            shown = name if name and name != email else email
            return f"{shown} ({email}, not in CRM)" if shown != email else f"{email} (not in CRM)"
        return f"{name} ({node})"
    return f"{name} ({node})"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _node_fact(g: nx.MultiDiGraph, node: str) -> Optional[str]:
    d = g.nodes[node]
    t, a = d.get("type"), d.get("attributes", {})
    if t == "account":
        bits = [f"Account {d.get('name')} ({node})"]
        if a.get("industry"):
            bits.append(f"is in {a['industry']}")
        if a.get("domain"):
            bits.append(f"{'with' if len(bits) > 1 else 'has'} domain {a['domain']}")
        if len(bits) == 1:
            return None
        return " ".join(bits) + "."
    if t == "opportunity":
        parts = []
        if a.get("stage"):
            parts.append(f"stage {a['stage']}")
        money = _money(a.get("amount"), a.get("currency"))
        if money:
            parts.append(f"amount {money}")
        if a.get("close_date"):
            parts.append(f"close date {_short_date(a['close_date'])}")
        if a.get("loss_reason"):
            parts.append(f"loss reason \"{a['loss_reason']}\"")
        return f"Opportunity '{d.get('name')}' ({node}): {', '.join(parts)}." if parts else None
    if t == "contact" and a.get("title") and not node.startswith(("INT:", "EXT:")):
        return f"{d.get('name')} ({node}) is {a['title']}."
    return None


def describe_subgraph(node_ids: list[str]) -> list[str]:
    """Turn nodes/edges into plain-text facts for the prompt,
    e.g. "Opportunity 'Enterprise Q4' (OPP-001) belongs to account Figma Inc. (ACC-001)".

    Describes the given nodes and every edge between two of them. Recipients and
    attendees are grouped into one sentence per email or meeting.
    """
    g = _graph()
    if g is None or not node_ids:
        return []
    keep = []
    for n in node_ids:
        c = _canonical(g, n)
        if c and c not in keep:
            keep.append(c)
    keep_set = set(keep)
    order = {"account": 0, "opportunity": 1, "contact": 2, "meeting": 3, "email": 4}
    keep.sort(key=lambda n: (order.get(g.nodes[n].get("type"), 9), n))

    facts: list[str] = []
    for n in keep:
        f = _node_fact(g, n)
        if f:
            facts.append(f)

    grouped: dict[tuple[str, str], list[str]] = {}
    for u, v, rt in sorted(g.edges(keys=True), key=lambda e: (order.get(g.nodes[e[0]].get("type"), 9), e)):
        if u not in keep_set or v not in keep_set:
            continue
        L = lambda x: _label(g, x)  # noqa: E731
        if rt in ("sent_to", "attended_by", "mentions", "about"):
            grouped.setdefault((u, rt), []).append(L(v))
        elif rt == "works_at":
            how = g.nodes[u].get("attributes", {}).get("matched_by")
            note = f" (matched by email {how})" if u.startswith("EXT:") and how else ""
            facts.append(f"{L(u)} works at {L(v)}{note}.")
        elif rt == "belongs_to":
            facts.append(f"Opportunity '{g.nodes[u].get('name')}' ({u}) belongs to {L(v)}.")
        elif rt == "has_contact":
            facts.append(f"The primary contact for {L(u)} is {L(v)}.")
        elif rt == "sent_by":
            facts.append(f"{L(u)[0].upper() + L(u)[1:]} was sent by {L(v)}.")
        else:
            facts.append(f"{L(u)} {rt.replace('_', ' ')} {L(v)}.")

    verbs = {"sent_to": "was sent to", "attended_by": "was attended by",
             "about": "is about", "mentions": "mentions"}
    for (u, rt), targets in grouped.items():
        subject = _label(g, u)
        facts.append(f"{subject[0].upper() + subject[1:]} {verbs[rt]} {_join(sorted(targets))}.")

    seen: set[str] = set()
    return [f for f in facts if not (f in seen or seen.add(f))]