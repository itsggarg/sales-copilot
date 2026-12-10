"""ChromaDB unstructured store.

Every chunk is stored with flat, scalar metadata:
    chunk_id, source_type, source_file, source_record_id, account_id, opportunity_id,
    timestamp (ISO string), ts_epoch (int seconds, for range filters), speaker,
plus any other scalar keys from Chunk.metadata (subject, thread_id, ...).

Chroma rejects None, so missing values are stored as "" (and ts_epoch as -1).
Range operators ($gte/$lte) only work on numbers, which is why ts_epoch exists.
"""
from __future__ import annotations

import dataclasses
from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional

import chromadb

import settings
from src.llm.client import embed
from schemas import Chunk
from src.utils.logger import get_logger

logger = get_logger(__name__)

_COLLECTION_NAME = getattr(settings, "CHROMA_COLLECTION", None) or "sales_chunks"
_CORE_KEYS = ("chunk_id", "source_type", "source_file", "source_record_id",
              "account_id", "opportunity_id", "timestamp", "speaker")
_INTERNAL_KEYS = ("ts_epoch",)
_NO_TIME = -1

_client = None
_collection = None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _chroma_dir() -> Path:
    raw = getattr(settings, "CHROMA_DIR", None)
    if not raw:
        raw = Path(getattr(settings, "STORE_DIR", None) or "data/store") / "chroma"
    path = Path(raw)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(_chroma_dir()))
    return _client


def _to_epoch(val: Any, end_of_day: bool = False) -> int:
    """ISO datetime/date (or datetime/date object) -> UTC epoch seconds; -1 if unparseable.

    A bare date ("2026-12-31") means midnight, or 23:59:59 when end_of_day is True,
    so an end bound includes the whole day.
    """
    if val is None or val == "":
        return _NO_TIME
    try:
        if isinstance(val, datetime):
            dt = val
        elif isinstance(val, date):
            dt = datetime(val.year, val.month, val.day)
            if end_of_day:
                dt = dt.replace(hour=23, minute=59, second=59)
        else:
            s = str(val).strip()
            if s.endswith(("Z", "z")):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if len(s) == 10 and end_of_day:
                dt = dt.replace(hour=23, minute=59, second=59)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except (ValueError, TypeError, OverflowError):
        logger.warning("Unparseable timestamp %r; time filters will skip this chunk", val)
        return _NO_TIME


def _scalar(val: Any) -> str | int | float | bool:
    """Make a value Chroma-safe: None -> "", lists/dicts -> JSON string."""
    if val is None:
        return ""
    if isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    try:
        return json.dumps(val, default=str)
    except (TypeError, ValueError):
        return str(val)


def _get(obj: Any, name: str) -> Any:
    return getattr(obj, name, None)


def _build_metadata(chunk: Chunk) -> dict[str, Any]:
    extra = _get(chunk, "metadata") or {}
    meta: dict[str, Any] = {}

    # Extra keys first, so the core fields on the Chunk always win.
    for k, v in extra.items():
        if k not in _INTERNAL_KEYS:
            meta[str(k)] = _scalar(v)

    for key in _CORE_KEYS:
        val = _get(chunk, key)
        if val is None:
            val = extra.get(key)
        meta[key] = _scalar(val)

    meta["ts_epoch"] = _to_epoch(meta.get("timestamp"))
    return meta


def _chunk_fields() -> set[str]:
    if dataclasses.is_dataclass(Chunk):
        return {f.name for f in dataclasses.fields(Chunk)}
    for attr in ("model_fields", "__fields__"):  # pydantic v2 / v1
        fields = getattr(Chunk, attr, None)
        if fields:
            return set(fields)
    return set()


def _make_chunk(chunk_id: str, text: str, meta: dict[str, Any], score: float) -> Chunk:
    """Rebuild a Chunk from stored data, passing only the fields the Chunk class accepts."""
    accepted = _chunk_fields()
    meta = dict(meta or {})
    meta.pop("ts_epoch", None)

    def none_if_blank(v: Any) -> Any:
        return None if v == "" else v

    values: dict[str, Any] = {
        "chunk_id": chunk_id,
        "text": text or "",
        "source_type": meta.get("source_type", ""),
        "source_file": meta.get("source_file", ""),
        "source_record_id": meta.get("source_record_id", ""),
        "account_id": none_if_blank(meta.get("account_id")),
        "opportunity_id": none_if_blank(meta.get("opportunity_id")),
        "timestamp": none_if_blank(meta.get("timestamp")),
        "score": score,
    }
    # Everything not promoted to a top-level field stays in Chunk.metadata.
    extra = {k: none_if_blank(v) for k, v in meta.items()
             if k not in values or k not in accepted}
    extra.pop("chunk_id", None)
    if "score" not in accepted:
        extra["score"] = score
    values["metadata"] = extra

    kwargs = {k: v for k, v in values.items() if not accepted or k in accepted}
    return Chunk(**kwargs)


def _to_float_lists(vectors: Any) -> list[list[float]]:
    if hasattr(vectors, "tolist"):
        vectors = vectors.tolist()
    return [[float(x) for x in (v.tolist() if hasattr(v, "tolist") else v)] for v in vectors]


def _batch_size() -> int:
    try:
        return max(1, min(int(_get_client().get_max_batch_size()), 1000))
    except Exception:
        return 500


def _where(clauses: list[dict]) -> Optional[dict]:
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _id_clause(key: str, ids: list[str]) -> dict:
    ids = list(dict.fromkeys(str(i) for i in ids))
    return {key: ids[0]} if len(ids) == 1 else {key: {"$in": ids}}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def init_collection():
    """Open (or create) the persistent Chroma collection at settings.CHROMA_DIR and return it.

    Uses cosine distance and no built-in embedding function: vectors always come
    from llm.client.embed, so the model is set in one place (config.py).
    """
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
    return _collection


def wipe_all() -> None:
    """Delete and recreate the collection (used by `refresh --full`)."""
    global _collection
    try:
        _get_client().delete_collection(_COLLECTION_NAME)
    except Exception:  # collection did not exist yet
        pass
    _collection = None
    init_collection()


def add_chunks(chunks: list[Chunk]) -> int:
    """Embed chunk texts via llm.client.embed and upsert them with metadata
    (source_type, source_file, source_record_id, account_id, opportunity_id, timestamp, speaker).
    None values are stored as "" because Chroma rejects None. Returns count added."""
    if not chunks:
        return 0

    # Drop empty texts and duplicate ids (Chroma rejects duplicate ids in one call; last wins).
    unique: dict[str, Chunk] = {}
    for ch in chunks:
        text = (_get(ch, "text") or "").strip()
        cid = _get(ch, "chunk_id")
        if not text or not cid:
            logger.warning("Skipping chunk with empty text or id: %r", cid)
            continue
        unique[str(cid)] = ch
    if not unique:
        return 0

    collection = init_collection()
    ids = list(unique)
    items = list(unique.values())
    size = _batch_size()
    added = 0

    for start in range(0, len(ids), size):
        batch_ids = ids[start:start + size]
        batch = items[start:start + size]
        texts = [ch.text.strip() for ch in batch]
        vectors = _to_float_lists(embed(texts))
        if len(vectors) != len(texts):
            raise ValueError(f"embed() returned {len(vectors)} vectors for {len(texts)} texts")
        try:
            collection.upsert(
                ids=batch_ids,
                documents=texts,
                embeddings=vectors,
                metadatas=[_build_metadata(ch) for ch in batch],
            )
        except Exception as exc:
            if "dimension" in str(exc).lower():
                raise RuntimeError(
                    "Embedding size does not match the stored collection. The embedding "
                    "model probably changed; run `python main.py refresh --full`."
                ) from exc
            raise
        added += len(batch_ids)

    return added


def delete_by_source_file(source_file: str) -> int:
    """Delete all chunks whose metadata source_file matches. Returns count removed."""
    collection = init_collection()
    found = collection.get(where={"source_file": source_file}, include=[])
    ids = found.get("ids") or []
    if ids:
        size = _batch_size()
        for start in range(0, len(ids), size):
            collection.delete(ids=ids[start:start + size])
    return len(ids)


def search(query: str, top_k: int, account_ids: Optional[list[str]] = None,
           opportunity_ids: Optional[list[str]] = None, time_range: Optional[tuple[str, str]] = None) -> list[Chunk]:
    """Embed the query and return the top_k most similar chunks.

    Applies metadata filters (account/opportunity/time) when given. Chunk.score = similarity in [0, 1]
    (convert Chroma distance). Returns [] when nothing matches.

    account_ids / opportunity_ids: None = no filter, [] = nothing allowed (returns []),
    ["*"] = all. time_range: (start, end), ISO strings, either side may be None;
    bare dates are inclusive of the whole day. Chunks without a timestamp are
    excluded when a time filter is set.
    """
    if not query or not query.strip() or top_k <= 0:
        return []

    clauses: list[dict] = []
    for key, ids in (("account_id", account_ids), ("opportunity_id", opportunity_ids)):
        if ids is None or "*" in ids:
            continue
        if not ids:
            return []
        clauses.append(_id_clause(key, ids))

    if time_range:
        start, end = (list(time_range) + [None, None])[:2]
        if start:
            clauses.append({"ts_epoch": {"$gte": _to_epoch(start)}})
        if end:
            clauses.append({"ts_epoch": {"$lte": _to_epoch(end, end_of_day=True)}})
        if start or end:
            clauses.append({"ts_epoch": {"$gte": 0}})  # drop chunks with no timestamp

    collection = init_collection()
    total = collection.count()
    if total == 0:
        return []

    query_vec = _to_float_lists(embed([query.strip()]))[0]
    result = collection.query(
        query_embeddings=[query_vec],
        n_results=min(top_k, total),
        where=_where(clauses),
        include=["documents", "metadatas", "distances"],
    )

    ids = (result.get("ids") or [[]])[0]
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    chunks: list[Chunk] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        # Cosine distance = 1 - cosine similarity; clamp to [0, 1].
        score = max(0.0, min(1.0, 1.0 - float(dist)))
        chunks.append(_make_chunk(cid, doc, meta or {}, round(score, 4)))
    return chunks


def count() -> int:
    """Return the number of stored chunks (used for status and ensure_store_ready)."""
    try:
        return init_collection().count()
    except Exception as exc:
        logger.warning("Could not open Chroma collection: %s", exc)
        return 0