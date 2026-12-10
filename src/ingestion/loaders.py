"""Read the fixed local files in data/raw/ into RawRecord objects."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import settings
from schemas import RawRecord

logger = logging.getLogger(__name__)

_CRM_SOURCE_TYPES: dict[str, str] = {
    "accounts": "crm_account",
    "contacts": "crm_contact",
    "opportunities": "crm_opportunity",
    "opportunity_history": "crm_opportunity_history",
}

_PRIMARY_KEYS: dict[str, str] = {
    "crm_account": "account_id",
    "crm_contact": "contact_id",
    "crm_opportunity": "opportunity_id",
    "crm_opportunity_history": "history_id",
}


def _get_raw_dir() -> Path:
    """Return the configured raw-data directory."""
    return Path(settings.RAW_DIR)


def _relative_source_file(path: Path, raw_dir: Path | None = None) -> str:
    """Return path relative to RAW_DIR (or fallback) using POSIX separators."""
    resolved_path = path.resolve()
    base = raw_dir or _get_raw_dir()
    if base is not None:
        resolved_base = base.resolve()
        try:
            return resolved_path.relative_to(resolved_base).as_posix()
        except ValueError:
            pass

    parts = resolved_path.parts
    if "raw" in parts:
        idx = len(parts) - 1 - parts[::-1].index("raw")
        rel_parts = parts[idx + 1 :]
        if rel_parts:
            return Path(*rel_parts).as_posix()

    return path.name


def _convert_crm_value(key: str, value: Any) -> Any:
    """Convert CRM CSV field values: amount -> float, is_primary -> bool, blank -> None."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned == "" or cleaned.lower() in {"null", "none", "nan"}:
            return None
    else:
        cleaned = value

    if key == "amount":
        try:
            return float(str(cleaned).replace(",", "").strip())
        except (TypeError, ValueError):
            logger.warning("Failed to convert amount=%r to float; keeping raw value", value)
            return cleaned

    if key == "is_primary":
        if isinstance(cleaned, bool):
            return cleaned
        lowered = str(cleaned).strip().lower()
        if lowered in {"true", "1", "yes", "y", "t"}:
            return True
        if lowered in {"false", "0", "no", "n", "f"}:
            return False
        logger.warning("Failed to convert is_primary=%r to bool; keeping raw value", value)
        return cleaned

    return cleaned


def _resolve_crm_source_type(path: Path) -> str:
    """Derive source_type from CRM filename (e.g., accounts.csv -> crm_account)."""
    stem = path.stem.lower()
    if stem in _CRM_SOURCE_TYPES:
        return _CRM_SOURCE_TYPES[stem]
    for prefix, source_type in _CRM_SOURCE_TYPES.items():
        if stem == prefix or stem.startswith(f"{prefix}_") or stem.endswith(f"_{prefix}"):
            return source_type
    raise ValueError(f"Unsupported CRM filename: {path.name}")


def _extract_record_id(row: dict[str, Any], source_type: str, row_index: int) -> str:
    """Extract primary key from row for a given CRM source_type."""
    pk_col = _PRIMARY_KEYS.get(source_type)
    if pk_col and row.get(pk_col) is not None:
        return str(row[pk_col])

    for key, val in row.items():
        if key and key.endswith("_id") and val is not None:
            return str(val)

    return f"{source_type}_{row_index}"


def _build_raw_record(
    *,
    record_id: str,
    source_type: str,
    source_file: str,
    content: str,
    metadata: dict[str, Any],
) -> RawRecord:
    """Construct RawRecord cleanly across common schema field naming conventions."""
    kwargs: dict[str, Any] = {
        "record_id": record_id,
        "source_type": source_type,
        "source_file": source_file,
        "content": content,
        "metadata": metadata,
    }
    try:
        return RawRecord(**kwargs)
    except TypeError:
        # Fallback if the schema uses `doc_type` or `raw_type` instead of `source_type`
        fields = getattr(RawRecord, "model_fields", None) or getattr(
            RawRecord, "__dataclass_fields__", {}
        )
        alt_kwargs = dict(kwargs)
        if "source_type" not in fields:
            alt_kwargs.pop("source_type", None)
            for candidate in ("doc_type", "record_type", "type"):
                if candidate in fields:
                    alt_kwargs[candidate] = source_type
                    break
        return RawRecord(**alt_kwargs)


def load_crm(path: Path, raw_dir: Path | None = None) -> list[RawRecord]:
    """Parse one CRM CSV (accounts/contacts/opportunities/opportunity_history) into RawRecords.

    source_type is derived from the filename (crm_account, crm_contact, crm_opportunity, crm_opportunity_history).
    record_id = the row's primary key (history_id for opportunity_history). content = "" and all
    columns go into metadata (types converted: amount -> float, is_primary -> bool, blank -> None).
    source_file is the path relative to settings.RAW_DIR.
    """
    csv_path = Path(path)
    source_type = _resolve_crm_source_type(csv_path)
    source_file = _relative_source_file(csv_path, raw_dir=raw_dir)
    records: list[RawRecord] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, raw_row in enumerate(reader, start=1):
            # Ignore extra columns from trailing commas (key is None in csv.DictReader)
            cleaned_row: dict[str, Any] = {
                key: _convert_crm_value(key, val)
                for key, val in raw_row.items()
                if key is not None
            }
            record_id = _extract_record_id(cleaned_row, source_type, idx)
            records.append(
                _build_raw_record(
                    record_id=record_id,
                    source_type=source_type,
                    source_file=source_file,
                    content="",
                    metadata=cleaned_row,
                )
            )

    return records


def load_emails(path: Path, raw_dir: Path | None = None) -> list[RawRecord]:
    """Parse emails.jsonl (one JSON email per line) into RawRecords of type "email".

    record_id = email_id; content = body; metadata = thread_id, subject, from, to, cc, sent_at.
    Skips and logs malformed lines instead of failing the whole file.
    """
    jsonl_path = Path(path)
    source_file = _relative_source_file(jsonl_path, raw_dir=raw_dir)
    records: list[RawRecord] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning(
                    "Skipping malformed JSON in %s at line %d: %s",
                    jsonl_path,
                    line_no,
                    exc,
                )
                continue

            if not isinstance(payload, dict):
                logger.warning(
                    "Skipping non-object JSON line in %s at line %d (got %s)",
                    jsonl_path,
                    line_no,
                    type(payload).__name__,
                )
                continue

            email_id = payload.get("email_id") or payload.get("id")
            if not email_id:
                logger.warning(
                    "Skipping email record in %s at line %d missing email_id",
                    jsonl_path,
                    line_no,
                )
                continue

            body = payload.get("body")
            content = "" if body is None else str(body)

            metadata: dict[str, Any] = {
                "thread_id": payload.get("thread_id"),
                "subject": payload.get("subject"),
                "from": payload.get("from"),
                "to": payload.get("to"),
                "cc": payload.get("cc"),
                "sent_at": payload.get("sent_at"),
            }

            records.append(
                _build_raw_record(
                    record_id=str(email_id),
                    source_type="email",
                    source_file=source_file,
                    content=content,
                    metadata=metadata,
                )
            )

    return records


def _format_transcript_turns(turns: Any) -> str:
    """Join transcript turns into 'Speaker: text' lines."""
    if not isinstance(turns, list):
        return ""

    lines: list[str] = []
    for turn in turns:
        if isinstance(turn, dict):
            speaker = (
                turn.get("speaker")
                or turn.get("author")
                or turn.get("name")
                or "Speaker"
            )
            text = turn.get("text") if turn.get("text") is not None else turn.get("content", "")
            lines.append(f"{speaker}: {text}")
        elif turn is not None:
            lines.append(str(turn))

    return "\n".join(lines)


def load_meetings(path: Path, raw_dir: Path | None = None) -> list[RawRecord]:
    """Parse one meeting JSON file into RawRecords of type "meeting".

    record_id = meeting_id; content = transcript turns joined as "Speaker: text" lines;
    metadata = title, start_time, end_time, source_tool, attendees, summary (may be None),
    and the raw transcript turns list (needed by the transcript chunker).
    """
    json_path = Path(path)
    source_file = _relative_source_file(json_path, raw_dir=raw_dir)

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    items = data if isinstance(data, list) else [data]
    records: list[RawRecord] = []

    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            logger.warning("Skipping non-object meeting entry in %s at index %d", json_path, idx)
            continue

        meeting_id = item.get("meeting_id") or item.get("id") or json_path.stem
        turns = item.get("transcript_turns")
        if turns is None:
            turns = item.get("turns")
        if turns is None:
            turns = item.get("transcript")
        if not isinstance(turns, list):
            turns = []

        content = _format_transcript_turns(turns)

        metadata: dict[str, Any] = {
            "title": item.get("title"),
            "start_time": item.get("start_time"),
            "end_time": item.get("end_time"),
            "source_tool": item.get("source_tool"),
            "attendees": item.get("attendees"),
            "summary": item.get("summary"),
            "transcript_turns": turns,
        }

        records.append(
            _build_raw_record(
                record_id=str(meeting_id),
                source_type="meeting",
                source_file=source_file,
                content=content,
                metadata=metadata,
            )
        )

    return records


def _iter_candidate_files(root: Path, only_files: list[str] | None = None) -> list[Path]:
    """Return sorted candidate files under root, filtered by only_files if provided."""
    if only_files is not None:
        files: list[Path] = []
        for rel in only_files:
            rel_path = Path(rel)
            candidate = rel_path if rel_path.is_absolute() else (root / rel_path)
            if candidate.is_file():
                files.append(candidate)
            else:
                logger.warning("Requested file not found in only_files: %s", rel)
        return files

    if not root.exists():
        logger.warning("RAW_DIR does not exist: %s", root)
        return []

    return sorted(p for p in root.rglob("*") if p.is_file())


def load_all(raw_dir: Path, only_files: list[str] | None = None) -> list[RawRecord]:
    """Load every supported file under raw_dir (or only the given relative paths).

    Routes each file to load_crm / load_emails / load_meetings by folder and extension.
    users.json is ignored here. `only_files` is used by incremental refresh.
    """
    base_dir = Path(raw_dir)
    all_records: list[RawRecord] = []

    for file_path in _iter_candidate_files(base_dir, only_files=only_files):
        name = file_path.name.lower()
        suffix = file_path.suffix.lower()

        if name == "users.json":
            continue

        rel_parts = set()
        try:
            rel_parts = {p.lower() for p in file_path.resolve().relative_to(base_dir.resolve()).parts[:-1]}
        except ValueError:
            rel_parts = {p.lower() for p in file_path.parts[:-1]}

        if suffix == ".csv" or "crm" in rel_parts:
            all_records.extend(load_crm(file_path, raw_dir=base_dir))
        elif suffix == ".jsonl" or name == "emails.jsonl" or "email" in rel_parts or "emails" in rel_parts:
            all_records.extend(load_emails(file_path, raw_dir=base_dir))
        elif suffix == ".json" and ("meeting" in rel_parts or "meetings" in rel_parts or name.startswith("meeting")):
            all_records.extend(load_meetings(file_path, raw_dir=base_dir))
        elif suffix == ".json":
            # Fallback for JSON files in meetings folder or general meeting JSONs
            all_records.extend(load_meetings(file_path, raw_dir=base_dir))

    return all_records