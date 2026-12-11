"""Ingestion orchestration behind `python main.py refresh`.

Design in one paragraph
-----------------------
Entities, links and the graph depend on *every* file (a new account can change how an old email
resolves), so both refresh modes first load + clean + extract + resolve + link ALL raw files in
memory. That is cheap at prototype scale and needs no LLM calls when use_llm is off.
The expensive writes (SQL rows, embeddings) are then limited to the files that need them:

* full_rebuild        -> every file.
* incremental_refresh -> new + modified files, plus any *unchanged* file whose emails/meetings now
                         resolve to a different account/opportunity than the one stored in SQL.

Record-level links (account_id, opportunity_id) are computed once and stamped on both the SQL rows and the
chunks, so SQL and the vector store can never disagree about which account a record belongs to.

The manifest is written last. If anything fails midway, the next `refresh` sees the same files as
new/modified and simply redoes them (deletes are idempotent).
"""
from __future__ import annotations

import dataclasses
import inspect
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.ingestion import change_detector, chunker, cleaner, entity_extractor, loaders
from schemas import Chunk, Entity, ExtractedInsight, RawRecord, Relation, RefreshSummary
from src.ingestion import insight_extractor
from src.storage import entity_resolver, knowledge_graph, sql_store, vector_store
import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Record types that carry free text (chunked + vector-indexed) and need account/opportunity resolution.
# CRM rows already carry explicit ids and go to SQL only.
_UNSTRUCTURED_TYPES = {"email", "meeting"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _call(fn, *args, **optional):
    """Call fn(*args) and pass each optional kwarg only if fn's signature accepts it.

    Lets the pipeline use optional features (e.g. extract_all(use_llm=...)) without breaking
    if a stub does not take them.
    """
    params = inspect.signature(fn).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {k: v for k, v in optional.items() if takes_any or k in params}
    return fn(*args, **kwargs)


@contextmanager
def _stage(timings: dict[str, float], name: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round(time.perf_counter() - start, 3)
        logger.info("stage %-18s %.2fs", name, timings[name])


def _normalize_links(result: Any) -> dict[str, str | None]:
    """Accept whatever link_record_to_entities returns (dict, tuple, object) -> uniform dict."""
    if result is None:
        return {"account_id": None, "opportunity_id": None}
    if isinstance(result, dict):
        account_id, opportunity_id = result.get("account_id"), result.get("opportunity_id")
    elif isinstance(result, (tuple, list)):
        account_id, opportunity_id = (list(result) + [None, None])[:2]
    else:
        account_id, opportunity_id = getattr(result, "account_id", None), getattr(result, "opportunity_id", None)
    return {"account_id": account_id or None, "opportunity_id": opportunity_id or None}


def _clone_with_metadata(record: RawRecord, extra: dict[str, Any]) -> RawRecord:
    metadata = {**(record.metadata or {}), **extra}
    if hasattr(record, "model_copy"):  # pydantic
        return record.model_copy(update={"metadata": metadata})
    return dataclasses.replace(record, metadata=metadata)


def _flatten_metadata(metadata: dict[str, Any]) -> None:
    """Chroma metadata must be scalars: join lists into strings (in place)."""
    for key, value in list(metadata.items()):
        if isinstance(value, (list, tuple)):
            metadata[key] = ", ".join("" if v is None else str(v) for v in value)
        elif isinstance(value, dict):
            metadata[key] = str(value)


# ---------------------------------------------------------------------------
# Loading, cleaning, entity resolution, linking  ("the world")
# ---------------------------------------------------------------------------

@dataclass
class _World:
    records: list[RawRecord]
    entities: list[Entity]
    relations: list[Relation]
    index: Any
    links: dict[str, dict[str, str | None]]      # record_id -> {"account_id", "opportunity_id"}
    hashes: dict[str, str]                       # relative file path -> sha256 (taken BEFORE loading)
    stats: dict[str, int] = field(default_factory=dict)


def _hash_current_files(raw_dir: Path) -> dict[str, str]:
    """Hash every ingestible file once, up front, so an edit made during the run is caught next time."""
    return {rel: change_detector.compute_file_hash(raw_dir / rel) for rel in change_detector.list_raw_files(raw_dir)}


def _require_raw_dir(raw_dir: Path) -> None:
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {raw_dir}. "
            "Create data/raw and add the source files before refreshing."
        )


def _add_link_relations(
    entities: list[Entity],
    relations: list[Relation],
    records: list[RawRecord],
    links: dict[str, dict[str, str | None]],
) -> None:
    """Add email/meeting nodes and email/meeting --about--> opportunity edges derived from the resolved links.

    Skips anything the extractor already produced. build_graph drops edges whose endpoints are
    missing, so the nodes must exist for the opportunity neighbourhood to include emails and meetings.
    """
    entity_ids = {e.entity_id for e in entities}
    connected = {(r.from_id, r.to_id) for r in relations}

    for record in records:
        if record.source_type not in _UNSTRUCTURED_TYPES:
            continue
        link = links.get(record.record_id) or {}
        metadata = record.metadata or {}

        if record.record_id not in entity_ids:
            entities.append(
                Entity(
                    entity_id=record.record_id,
                    type=record.source_type,
                    name=str(metadata.get("subject") or metadata.get("title") or record.record_id),
                    attributes={"account_id": link.get("account_id"), "opportunity_id": link.get("opportunity_id")},
                )
            )
            entity_ids.add(record.record_id)

        opportunity_id = link.get("opportunity_id")
        if opportunity_id and (record.record_id, opportunity_id) not in connected:
            relations.append(Relation(
                from_id=record.record_id,
                to_id=opportunity_id,
                relation_type="about",
                source_file=record.source_file,
                source_record_id=record.record_id,
            ))
            connected.add((record.record_id, opportunity_id))


def _build_world(raw_dir: Path, hashes: dict[str, str], timings: dict[str, float]) -> _World:
    """load_all -> clean_all -> extract_all -> resolve_entities -> index -> link every email/meeting."""
    with _stage(timings, "load"):
        records = loaders.load_all(raw_dir)

    with _stage(timings, "clean"):
        records = cleaner.clean_all(records)

    with _stage(timings, "extract"):
        use_llm = bool(getattr(settings, "USE_LLM_EXTRACTION", False))
        entities, relations = _call(entity_extractor.extract_all, records, use_llm=use_llm)
        entities, relations = list(entities), list(relations)

    with _stage(timings, "resolve"):
        entities = list(entity_resolver.resolve_entities(entities))
        relations = list(entity_resolver.resolve_relations(relations, entities))
        index = entity_resolver.build_entity_index(entities)
        links: dict[str, dict[str, str | None]] = {}
        for record in records:
            if record.source_type in _UNSTRUCTURED_TYPES:
                links[record.record_id] = _normalize_links(
                    entity_resolver.link_record_to_entities(record, index)
                )
        _add_link_relations(entities, relations, records, links)

    unresolved = sum(1 for link in links.values() if not link["account_id"])
    if unresolved:
        logger.warning("%d email/meeting record(s) did not resolve to any account", unresolved)

    return _World(records, entities, relations, index, links, hashes)


# ---------------------------------------------------------------------------
# Writing to the stores
# ---------------------------------------------------------------------------

def _chunk_view(record: RawRecord) -> dict[str, Any]:
    """Flatten a RawRecord into the dict shape chunker.chunk_record understands.

    The chunker looks for subject / timestamp / turns / summary as top-level keys, but loaders put
    them inside record.metadata. Transcript turns are masked here because cleaner.clean_all only
    cleans record.content, not the raw turns list kept in metadata.
    """
    metadata = record.metadata or {}
    view: dict[str, Any] = {
        "record_id": record.record_id,
        "source_type": record.source_type,
        "source_file": record.source_file,
        "content": record.content,
    }

    if record.source_type == "meeting":
        turns = []
        for turn in metadata.get("transcript_turns") or []:
            if not isinstance(turn, dict):
                continue
            text = cleaner.strip_pii_and_noise(str(turn.get("text") or turn.get("content") or ""))
            if text:
                turns.append({**turn, "text": text})
        summary = metadata.get("summary")
        view.update(
            title=metadata.get("title"),
            start_time=metadata.get("start_time"),
            turns=turns,
            summary=cleaner.strip_pii_and_noise(summary) if isinstance(summary, str) else None,
        )
    else:
        subject = metadata.get("subject")
        view.update(
            subject=cleaner.strip_pii_and_noise(subject) if isinstance(subject, str) else subject,
            thread_id=metadata.get("thread_id"),
            timestamp=metadata.get("sent_at"),
        )
    return view


def _stamp_chunk(chunk: Chunk, record: RawRecord, link: dict[str, str | None]) -> None:
    """Attach source file, source record and the record-level account/opportunity links to a chunk."""
    metadata = chunk.metadata
    metadata.update(
        source_file=record.source_file,
        source_record_id=record.record_id,
        account_id=link.get("account_id"),
        opportunity_id=link.get("opportunity_id"),
    )
    speakers = metadata.get("speakers")
    if speakers:
        metadata["speaker"] = ", ".join(str(s) for s in speakers)
    _flatten_metadata(metadata)

    for name, value in (
        ("source_file", record.source_file),
        ("account_id", link.get("account_id")),
        ("opportunity_id", link.get("opportunity_id")),
    ):
        if hasattr(chunk, name):
            try:
                setattr(chunk, name, value)
            except dataclasses.FrozenInstanceError:
                pass  # metadata already carries it


def _chunks_for(records: list[RawRecord], links: dict[str, dict[str, str | None]]) -> list[Chunk]:
    targets = [record for record in records if record.source_type in _UNSTRUCTURED_TYPES]
    views = [_chunk_view(record) for record in targets]
    try:
        chunks = chunker.chunk_all(views)
    except ValueError:
        # Preserve record-level isolation when one malformed record has no timestamp.
        chunks = []
        for record, view in zip(targets, views):
            try:
                chunks.extend(chunker.chunk_all([view]))
            except ValueError as exc:
                logger.warning("Skipping chunks for %s: %s", record.record_id, exc)

    tuple_links = {
        record_id: (link.get("account_id"), link.get("opportunity_id"))
        for record_id, link in links.items()
    }
    chunks = entity_resolver.link_unstructured_to_entities(chunks, tuple_links)
    records_by_id = {record.record_id: record for record in targets}
    for chunk in chunks:
        record = records_by_id.get(chunk.source_record_id)
        if record is not None:
            _stamp_chunk(chunk, record, links.get(record.record_id) or {})
    return chunks


def _delete_files(files: set[str]) -> None:
    _delete_files_with_status(files)


def _delete_files_with_status(files: set[str], retracted_files: set[str] | None = None) -> None:
    retracted_files = retracted_files or set()
    for rel in sorted(files):
        sql_store.delete_by_source_file(
            rel,
            memory_status="retracted" if rel in retracted_files else "superseded",
        )
        vector_store.delete_by_source_file(rel)
        logger.info("removed stored data for %s", rel)


def _memory_entries_for_files(
    world: _World,
    files: set[str],
    records: list[RawRecord],
) -> list[ExtractedInsight]:
    links = {record.record_id: world.links.get(record.record_id, {}) for record in records}
    entries = insight_extractor.extract_insights(records, links)

    entity_by_id = {entity.entity_id: entity for entity in world.entities}
    record_by_key = {
        (record.source_file, record.record_id): record for record in records
    }

    def account_id(entity_id: str | None) -> str | None:
        entity = entity_by_id.get(str(entity_id or ""))
        if entity is None:
            return None
        if entity.type == "account":
            return entity.entity_id
        value = (entity.attributes or {}).get("account_id")
        return str(value) if value else None

    def opportunity_id(entity_id: str | None) -> str | None:
        entity = entity_by_id.get(str(entity_id or ""))
        if entity is None:
            return None
        if entity.type == "opportunity":
            return entity.entity_id
        value = (entity.attributes or {}).get("opportunity_id")
        return str(value) if value else None

    for relation in world.relations:
        if relation.source_file not in files or not relation.source_record_id:
            continue
        source_record = record_by_key.get((relation.source_file, relation.source_record_id))
        if source_record is None:
            continue
        account = account_id(relation.from_id) or account_id(relation.to_id)
        opportunity = opportunity_id(relation.from_id) or opportunity_id(relation.to_id)
        entries.append(ExtractedInsight(
            source_type=source_record.source_type,
            source_file=relation.source_file,
            source_record_id=relation.source_record_id,
            insight_type="relationship",
            subject=relation.from_id,
            predicate=relation.relation_type,
            value=relation.to_id,
            evidence=f"{relation.from_id} {relation.relation_type} {relation.to_id}",
            account_id=account,
            opportunity_id=opportunity,
        ))
    return entries


def _write_files(
    world: _World,
    files: set[str],
    timings: dict[str, float],
    memory_only: bool = False,
    warnings: list[str] | None = None,
) -> int:
    """Write SQL rows and vectors for the records that came from `files`. Returns chunks written."""
    targets = [r for r in world.records if r.source_file in files]
    try:
        insights = _memory_entries_for_files(world, files, targets)
    except insight_extractor.InsightExtractionError as exc:
        warning = (
            "Structured insight extraction failed; core data will still be refreshed, "
            f"and memory sources will remain pending for retry. {exc}"
        )
        logger.warning(warning)
        if warnings is not None:
            warnings.append(warning)
    else:
        sql_store.replace_memory_entries(files, insights, world.hashes)

    if memory_only or not targets:
        return 0

    with _stage(timings, "write_sql"):
        # Links go in record.metadata (always works) and as a `links` kwarg (if upsert_records takes it).
        # world.links values are dicts {account_id, opportunity_id}; upsert_records expects
        # tuples (account_id, opportunity_id), so convert at the call site.
        sql_records = [
            _clone_with_metadata(r, world.links[r.record_id]) if r.record_id in world.links else r
            for r in targets
        ]
        links_tuples = {
            rid: (l["account_id"], l["opportunity_id"])
            for rid, l in world.links.items()
        }
        _call(sql_store.upsert_records, sql_records, links=links_tuples)
        for rel in sorted(files):
            sql_store.record_source_file(rel, world.hashes[rel])

    with _stage(timings, "write_vectors"):
        chunks = _chunks_for(targets, world.links)
        if chunks:
            vector_store.add_chunks(chunks)
    return len(chunks)


def _write_graph(world: _World, timings: dict[str, float]) -> None:
    with _stage(timings, "graph"):
        # build_graph keeps the graph in module state; `links` adds email/meeting -about-> account/opportunity
        # edges so the graph agrees with SQL and the vector store.
        links = {rid: (l["account_id"], l["opportunity_id"]) for rid, l in world.links.items()}
        resolved = sql_store.get_resolved_relationships()
        unresolved = {
            conflict["memory_key"]
            for conflict in sql_store.get_memory_conflicts(["*"])
            if conflict["insight_type"] == "relationship"
        }
        relations = []
        for relation in world.relations:
            key = sql_store.relationship_memory_key(
                relation.from_id,
                relation.relation_type,
                relation.to_id,
            )
            if key not in unresolved and key not in resolved:
                relations.append(relation)
        relations.extend(
            Relation(from_id=source, to_id=target, relation_type=relation_type)
            for source, relation_type, target in resolved.values()
        )
        _call(knowledge_graph.build_graph, world.entities, relations, links=links)
        knowledge_graph.save_graph()


def _stale_link_files(world: _World, already: set[str]) -> set[str]:
    """Files NOT being rewritten whose emails/meetings now resolve to a different account/opportunity in SQL."""
    stored: dict[str, tuple[str | None, str | None]] = {}
    for table, key in (("emails_meta", "email_id"), ("meetings", "meeting_id")):
        for row in sql_store.run_query(f"SELECT {key} AS rid, account_id, opportunity_id FROM {table}", ()):
            stored[row["rid"]] = (row["account_id"] or None, row["opportunity_id"] or None)

    stale: set[str] = set()
    for record in world.records:
        link = world.links.get(record.record_id)
        if link is None or record.source_file in already:
            continue
        if stored.get(record.record_id, (None, None)) != (link["account_id"], link["opportunity_id"]):
            stale.add(record.source_file)
    return stale


def _stale_relationship_files(world: _World, already: set[str]) -> set[str]:
    """Find unchanged files whose extracted relationship assertions changed."""
    stored = sql_store.get_current_memory_relationships()
    expected: dict[str, set[tuple[str, str, str, str]]] = {}
    for relation in world.relations:
        if not relation.source_file or not relation.source_record_id:
            continue
        expected.setdefault(relation.source_file, set()).add((
            relation.source_record_id,
            relation.from_id,
            relation.relation_type,
            relation.to_id,
        ))

    return {
        source_file
        for source_file in world.hashes
        if source_file not in already
        and stored.get(source_file, set()) != expected.get(source_file, set())
    }


# ---------------------------------------------------------------------------
# Manifest, wiping, summary
# ---------------------------------------------------------------------------

def _save_manifest(hashes: dict[str, str], previous: dict, written: set[str]) -> None:
    """Hashes for new/rewritten files; keep the old entry (and its ingested_at) for untouched files."""
    now = _now_iso()
    old_files = previous.get("files", {})
    files = {}
    for rel, digest in hashes.items():
        if rel in written or rel not in old_files:
            files[rel] = {"hash": digest, "ingested_at": now}
        else:
            files[rel] = old_files[rel]
    change_detector.save_manifest({"last_refresh": now, "files": files})


def _wipe_everything() -> None:
    sql_store.wipe_all(preserve_memory=True)
    vector_store.wipe_all()
    knowledge_graph.wipe_all()
    Path(settings.MANIFEST_PATH).unlink(missing_ok=True)


def _store_is_empty() -> bool:
    """True if there is nothing to update incrementally (no manifest, or SQL / vector store missing)."""
    try:
        if not change_detector.load_manifest().get("files"):
            return True
        if not sql_store.run_query("SELECT 1 AS n FROM accounts LIMIT 1", ()):
            return True
        return vector_store.count() == 0
    except Exception as exc:  # missing DB file, missing table, missing collection ...
        logger.info("store not ready (%s); treating as empty", exc)
        return True


# Candidate field names on RefreshSummary for each stat (schemas.py was not visible when this was written).
_SUMMARY_FIELDS: dict[str, tuple[str, ...]] = {
    "mode": ("mode",),
    "files_added": ("files_added", "added", "new_files", "added_files", "new"),
    "files_modified": ("files_modified", "modified", "changed", "files_changed", "modified_files", "changed_files"),
    "files_removed": ("files_removed", "removed", "deleted", "files_deleted", "removed_files", "deleted_files"),
    "files_relinked": ("files_relinked", "relinked"),
    "records": ("n_records", "records", "record_count", "records_loaded"),
    "chunks": ("n_chunks", "chunks", "chunk_count", "chunks_written", "chunks_added"),
    "entities": ("entities", "entity_count", "n_entities"),
    "relations": ("relations", "relation_count", "n_relations"),
    "seconds": ("seconds", "duration_sec", "duration_seconds", "elapsed_sec", "elapsed_seconds", "duration", "elapsed"),
    "timings": ("timings", "stage_timings"),
    "refreshed_at": ("last_refresh", "refreshed_at", "finished_at", "timestamp"),
    "up_to_date": ("up_to_date", "no_changes", "nothing_to_do"),
    "warnings": ("warnings",),
}


def _make_summary(**stats: Any) -> RefreshSummary:
    """Build RefreshSummary from a stats dict, matching whichever field names the dataclass defines.

    A field typed as a list gets the file names; otherwise it gets the count.
    """
    fields = {f.name: f for f in dataclasses.fields(RefreshSummary)}
    values: dict[str, Any] = {}
    for stat, candidates in _SUMMARY_FIELDS.items():
        if stat not in stats:
            continue
        name = next((c for c in candidates if c in fields), None)
        if name is None:
            continue
        value = stats[stat]
        if isinstance(value, (list, set)) and "list" not in str(fields[name].type).lower():
            value = len(value)
        elif isinstance(value, (list, set)):
            value = sorted(value)
        values[name] = value

    dropped = [k for k in stats if k not in {s for s, c in _SUMMARY_FIELDS.items() if any(x in fields for x in c)}]
    if dropped:
        logger.debug("RefreshSummary has no field for: %s", ", ".join(dropped))
    return RefreshSummary(**values)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def full_rebuild() -> RefreshSummary:
    """Wipe SQL, vector store, graph and manifest, then ingest every raw file from scratch.
    Steps: init stores -> load_all -> clean_all -> extract_all -> resolve_entities -> link records ->
    write SQL -> chunk_all -> link chunks -> write vectors -> build + save graph -> save manifest."""
    started = time.perf_counter()
    timings: dict[str, float] = {}
    raw_dir = Path(settings.RAW_DIR)
    _require_raw_dir(raw_dir)

    # Parse and validate the complete input before destroying a working store.
    hashes = _hash_current_files(raw_dir)
    world = _build_world(raw_dir, hashes, timings)

    with _stage(timings, "wipe"):
        _wipe_everything()
        sql_store.init_db()
        vector_store.init_collection()

    sql_store.retract_missing_memory_sources(set(hashes))
    warnings: list[str] = []
    chunk_count = _call(
        _write_files, world, set(hashes), timings, warnings=warnings
    )
    _write_graph(world, timings)
    _save_manifest(hashes, previous={}, written=set(hashes))

    return _make_summary(
        mode="full",
        files_added=sorted(hashes),
        files_modified=[],
        files_removed=[],
        files_relinked=[],
        records=len(world.records),
        chunks=chunk_count,
        entities=len(world.entities),
        relations=len(world.relations),
        seconds=round(time.perf_counter() - started, 2),
        timings=timings,
        refreshed_at=_now_iso(),
        up_to_date=False,
        warnings=warnings,
    )


def incremental_refresh() -> RefreshSummary:
    """Update only what changed.
    1. detect_changes(); if nothing changed return an empty summary.
    2. For deleted + modified files: sql_store.delete_by_source_file and vector_store.delete_by_source_file.
    3. For new + modified files: load -> clean -> chunk and write to SQL / vector store.
    4. Rebuild entities, links and the graph from all records (re-read from the raw files rather than SQL:
       SQL rows are flattened, raw records are what the extractor and resolver expect) and re-ingest any
       unchanged file whose emails/meetings now link to a different account/opportunity.
    5. Update manifest hashes and last_refresh."""
    started = time.perf_counter()
    timings: dict[str, float] = {}
    raw_dir = Path(settings.RAW_DIR)
    _require_raw_dir(raw_dir)

    changes = change_detector.detect_changes(raw_dir)
    new, modified, deleted = set(changes.new), set(changes.modified), set(changes.deleted)
    raw_changes = new | modified | deleted
    current_hashes = _hash_current_files(raw_dir)
    memory_backfill = sql_store.get_stale_memory_sources(current_hashes)
    if not raw_changes and not memory_backfill:
        logger.info("no changes detected")
        return _make_summary(
            mode="incremental", files_added=[], files_modified=[], files_removed=[], files_relinked=[],
            records=0, chunks=0, entities=0, relations=0,
            seconds=round(time.perf_counter() - started, 2), timings=timings,
            refreshed_at=change_detector.load_manifest().get("last_refresh"), up_to_date=True,
        )

    previous = change_detector.load_manifest()

    # A malformed changed file must not cause its valid stored version (or any
    # other store data) to be deleted first.
    hashes = current_hashes
    world = _build_world(raw_dir, hashes, timings)

    with _stage(timings, "delete"):
        sql_store.init_db()
        vector_store.init_collection()
        _delete_files_with_status(
            deleted | modified,
            retracted_files=deleted,
        )

    to_write = new | modified
    with _stage(timings, "relink_check"):
        stale_links = _stale_link_files(world, already=to_write)
        stale = set(stale_links)
        stale_relationships = _stale_relationship_files(world, already=to_write | stale)
        stale |= stale_relationships
        if stale:
            logger.info(
                "re-ingesting %d unchanged file(s) whose account/opportunity links or relationships changed: %s",
                len(stale), sorted(stale),
            )
            if raw_changes or stale_links:
                _delete_files(stale)
                to_write |= stale
            else:
                to_write |= stale_relationships | memory_backfill

    memory_only = not raw_changes and not stale_links
    if memory_only:
        to_write |= memory_backfill | stale_relationships
    warnings: list[str] = []
    chunk_count = _call(
        _write_files,
        world,
        to_write,
        timings,
        memory_only=memory_only,
        warnings=warnings,
    )
    memory_retry = memory_backfill - to_write
    if memory_retry:
        _call(
            _write_files,
            world,
            memory_retry,
            timings,
            memory_only=True,
            warnings=warnings,
        )
    _write_graph(world, timings)
    _save_manifest(hashes, previous=previous, written=to_write | memory_retry)

    return _make_summary(
        mode="incremental",
        files_added=sorted(new),
        files_modified=sorted(modified),
        files_removed=sorted(deleted),
        files_relinked=sorted(stale),
        records=len(world.records),
        chunks=chunk_count,
        entities=len(world.entities),
        relations=len(world.relations),
        seconds=round(time.perf_counter() - started, 2),
        timings=timings,
        refreshed_at=_now_iso(),
        up_to_date=False,
        warnings=warnings,
    )


def refresh(full: bool = False) -> RefreshSummary:
    """Entry point used by main.py: full_rebuild() if `full` or the store is empty, else incremental_refresh()."""
    if full:
        logger.info("full rebuild requested")
        return full_rebuild()
    if _store_is_empty():
        logger.info("store is empty or incomplete; running a full rebuild")
        return full_rebuild()
    return incremental_refresh()


def rebuild_graph() -> None:
    """Rebuild only the graph from current raw data and persisted relationship resolutions."""
    raw_dir = Path(settings.RAW_DIR)
    _require_raw_dir(raw_dir)
    timings: dict[str, float] = {}
    hashes = _hash_current_files(raw_dir)
    world = _build_world(raw_dir, hashes, timings)
    _write_graph(world, timings)