"""Split cleaned email / meeting text into retrievable chunks."""
from __future__ import annotations

import re
from typing import Any

import settings
from schemas import Chunk, RawRecord


_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


def _find_sentence_break(window: str, min_pos: int) -> int:
    """Return index after the last sentence boundary >= min_pos, or -1."""
    best = -1

    for match in _SENTENCE_BOUNDARY_RE.finditer(window):
        if match.end() >= min_pos:
            best = match.end()

    return best


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring sentence boundaries."""
    cleaned = text.strip()

    if not cleaned:
        return []

    if size <= 0:
        return [cleaned]

    safe_overlap = max(0, min(overlap, size - 1))

    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    min_break = max(1, size // 2)

    while start < length:
        if length - start <= size:
            tail = cleaned[start:].strip()
            if tail:
                chunks.append(tail)
            break

        hard_end = start + size
        window = cleaned[start:hard_end]

        split_offset = _find_sentence_break(window, min_break)

        if split_offset != -1:
            end = start + split_offset
        else:
            # Fall back to the last whitespace boundary.
            matches = list(_WHITESPACE_RE.finditer(window[min_break:]))

            if matches:
                ws_idx = min_break + matches[-1].start()
                end = start + ws_idx + len(matches[-1].group())
            else:
                end = hard_end

        piece = cleaned[start:end].strip()

        if piece:
            chunks.append(piece)

        next_start = end - safe_overlap

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def _get_attr_or_key(
    obj: Any,
    *names: str,
    default: Any = None,
) -> Any:
    """Get the first available attribute or dictionary key."""
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]

        if hasattr(obj, name):
            return getattr(obj, name)

    # RawRecord keeps subject / sent_at / start_time / transcript_turns / summary in .metadata.
    metadata = obj.get("metadata") if isinstance(obj, dict) else getattr(obj, "metadata", None)

    if isinstance(metadata, dict):
        for name in names:
            if metadata.get(name) is not None:
                return metadata[name]

    return default


def _require_timestamp(timestamp: Any, record_id: str) -> Any:
    """Ensure every generated chunk has a timestamp."""
    if timestamp is None or (
        isinstance(timestamp, str) and not timestamp.strip()
    ):
        raise ValueError(
            f"Record {record_id} is missing a timestamp"
        )

    return timestamp


def _format_turn(
    turn: Any,
) -> tuple[str, str, int | float | None]:
    """Normalize a transcript turn."""
    speaker = str(
        _get_attr_or_key(
            turn,
            "speaker",
            "role",
            default="Speaker",
        )
    ).strip() or "Speaker"

    line = str(
        _get_attr_or_key(
            turn,
            "text",
            "content",
            "utterance",
            default="",
        )
    ).strip()

    start_sec = _get_attr_or_key(
        turn,
        "start_sec",
        "start",
        "timestamp_sec",
        default=None,
    )

    return speaker, line, start_sec


def chunk_transcript(record: RawRecord) -> list[Chunk]:
    """
    Group consecutive speaker turns up to TRANSCRIPT_MAX_CHARS.

    Oversized individual turns are split while preserving speaker prefixes.

    If a meeting has a summary, emit an additional meeting_summary chunk.
    """
    max_chars = max(
        1,
        int(getattr(settings, "TRANSCRIPT_MAX_CHARS", 1500)),
    )

    meeting_id = str(
        _get_attr_or_key(
            record,
            "meeting_id",
            "id",
            "record_id",
            default="meeting",
        )
    )

    timestamp = _require_timestamp(
        _get_attr_or_key(
            record,
            "start_time",
            "timestamp",
            "created_at",
            default=None,
        ),
        meeting_id,
    )

    subject = _get_attr_or_key(
        record,
        "subject",
        "title",
        default=None,
    )

    thread_id = _get_attr_or_key(
        record,
        "thread_id",
        default=None,
    )

    source_file = str(
        _get_attr_or_key(record, "source_file", default="") or ""
    )

    raw_turns = _get_attr_or_key(
        record,
        "turns",
        "segments",
        "transcript_turns",
        default=[],
    ) or []

    formatted_turns: list[
        tuple[str, str, int | float | None]
    ] = []

    for turn in raw_turns:
        speaker, line, start_sec = _format_turn(turn)

        if line:
            formatted_turns.append(
                (speaker, f"{speaker}: {line}", start_sec)
            )

    # Fallback for plain-text transcripts.
    if not formatted_turns:
        fallback_text = str(
            _get_attr_or_key(
                record,
                "transcript",
                "body",
                "text",
                "content",
                default="",
            )
        ).strip()

        if fallback_text:
            for piece in chunk_text(
                fallback_text,
                max_chars,
                overlap=0,
            ):
                formatted_turns.append(
                    ("Speaker", f"Speaker: {piece}", None)
                )

    chunks: list[Chunk] = []
    chunk_idx = 0

    current_lines: list[str] = []
    current_speakers: list[str] = []
    current_starts: list[int | float] = []
    current_len = 0

    def _flush_turns() -> None:
        nonlocal chunk_idx
        nonlocal current_lines
        nonlocal current_speakers
        nonlocal current_starts
        nonlocal current_len

        if not current_lines:
            return

        body = "\n".join(current_lines).strip()

        if body:
            start_sec_range = (
                [min(current_starts), max(current_starts)]
                if current_starts
                else None
            )

            metadata: dict[str, Any] = {
                "speakers": list(dict.fromkeys(current_speakers)),
                "start_sec_range": start_sec_range,
                "subject": subject,
                "thread_id": thread_id,
                "account_id": None,
                "opportunity_id": None,
            }

            chunks.append(
                Chunk(
                    chunk_id=f"{meeting_id}-c{chunk_idx}",
                    text=body,
                    source_type="meeting_transcript",
                    source_file=source_file,
                    source_record_id=meeting_id,
                    timestamp=timestamp,
                    metadata=metadata,
                )
            )

            chunk_idx += 1

        current_lines = []
        current_speakers = []
        current_starts = []
        current_len = 0

    for speaker, formatted_line, start_sec in formatted_turns:
        sep_len = 1 if current_lines else 0
        added_len = sep_len + len(formatted_line)

        # Flush before adding a turn that exceeds the limit.
        if current_lines and current_len + added_len > max_chars:
            _flush_turns()

        # Split individual turns that exceed the limit.
        if len(formatted_line) > max_chars:
            prefix = f"{speaker}: "

            raw_line = (
                formatted_line[len(prefix):]
                if formatted_line.startswith(prefix)
                else formatted_line
            )

            available = max(1, max_chars - len(prefix))

            for sub_piece in chunk_text(
                raw_line,
                available,
                overlap=0,
            ):
                line_with_speaker = f"{prefix}{sub_piece}".strip()

                if not line_with_speaker:
                    continue

                current_lines.append(line_with_speaker)
                current_speakers.append(speaker)

                if start_sec is not None:
                    current_starts.append(start_sec)

                _flush_turns()

            continue

        current_lines.append(formatted_line)
        current_speakers.append(speaker)

        if start_sec is not None:
            current_starts.append(start_sec)

        current_len += added_len

    _flush_turns()

    # Emit one additional chunk if a summary exists.
    summary = str(
        _get_attr_or_key(
            record,
            "summary",
            default="",
        ) or ""
    ).strip()

    if summary:
        chunks.append(
            Chunk(
                chunk_id=f"{meeting_id}-c{chunk_idx}",
                text=summary,
                source_type="meeting_summary",
                source_file=source_file,
                source_record_id=meeting_id,
                timestamp=timestamp,
                metadata={
                    "speakers": [],
                    "start_sec_range": None,
                    "subject": subject,
                    "thread_id": thread_id,
                    "account_id": None,
                    "opportunity_id": None,
                },
            )
        )

    return chunks


def chunk_record(record: RawRecord) -> list[Chunk]:
    """
    Route records to the appropriate chunker.

    Emails: chunk subject + body.
    Meetings: chunk transcript and optional summary.
    CRM: return [].
    """
    source_type = str(
        _get_attr_or_key(
            record,
            "source_type",
            "record_type",
            "type",
            default="",
        )
    ).lower()

    if source_type.startswith("crm_") or source_type in {
        "crm",
        "crm_record",
        "account",
        "opportunity",
        "contact",
    }:
        return []

    if source_type in {
        "meeting",
        "meeting_transcript",
        "transcript",
    }:
        return chunk_transcript(record)

    record_id = str(
        _get_attr_or_key(
            record,
            "record_id",
            "id",
            "message_id",
            default="doc",
        )
    )

    subject = str(
        _get_attr_or_key(
            record,
            "subject",
            "title",
            default="",
        ) or ""
    ).strip()

    body = str(
        _get_attr_or_key(
            record,
            "body",
            "text",
            "content",
            default="",
        ) or ""
    ).strip()

    thread_id = _get_attr_or_key(
        record,
        "thread_id",
        default=None,
    )

    timestamp = _require_timestamp(
        _get_attr_or_key(
            record,
            "timestamp",
            "created_at",
            "sent_at",
            "date",
            default=None,
        ),
        record_id,
    )

    combined = (
        f"{subject}\n\n{body}".strip()
        if subject
        else body
    )

    source_file = str(
        _get_attr_or_key(record, "source_file", default="") or ""
    )

    chunk_size = int(getattr(settings, "CHUNK_SIZE_CHARS", 800))
    chunk_overlap = int(getattr(settings, "CHUNK_OVERLAP_CHARS", 100))

    pieces = chunk_text(
        combined,
        chunk_size,
        chunk_overlap,
    )

    return [
        Chunk(
            chunk_id=f"{record_id}-c{idx}",
            text=piece,
            source_type=source_type or "email",
            source_file=source_file,
            source_record_id=record_id,
            timestamp=timestamp,
            metadata={
                "subject": subject or None,
                "thread_id": thread_id,
                "timestamp": timestamp,
                "account_id": None,
                "opportunity_id": None,
            },
        )
        for idx, piece in enumerate(pieces)
        if piece.strip()
    ]


def chunk_all(records: list[RawRecord]) -> list[Chunk]:
    """Apply chunk_record to every record and flatten the results."""
    result: list[Chunk] = []

    for record in records:
        result.extend(chunk_record(record))

    return result