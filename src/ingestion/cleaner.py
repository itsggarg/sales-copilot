"""Raw data pipeline cleaning: de-duplication, PII/noise stripping, normalisation."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import hashlib
import logging
import re
from typing import Any

from schemas import RawRecord

import settings


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# PII PATTERNS
# ---------------------------------------------------------

_DEFAULT_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "PHONE": re.compile(
        r"(?<!\w)"
        r"(?:\+?\d{1,3}[\s.-])?"
        r"(?:\(?\d{2,4}\)?[\s.-])"
        r"\d{3,4}[\s.-]\d{3,4}"
        r"(?!\w)"
    ),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CARD": re.compile(
        r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)"
    ),
}


# ---------------------------------------------------------
# EMAIL NOISE PATTERNS
# ---------------------------------------------------------

_QUOTED_REPLY_BLOCK_RE = re.compile(
    r"(?is)(?:\n[ \t]*)*^On\s+[\s\S]{1,200}?\bwrote:[ \t]*\n[\s\S]*$",
    re.MULTILINE,
)

_CONFIDENTIALITY_BLOCK_RE = re.compile(
    r"(?is)"
    r"(?:\n[ \t]*)*"
    r"^[ \t*#-]*"
    r"(?:"
    r"confidential(?:ity)?(?:\s+(?:notice|disclaimer|statement|footer))?"
    r"|(?:notice\s*:\s*)?this\s+(?:email|e-mail|message|communication)"
    r"(?:\s+and\s+any\s+attachments)?"
    r"\s+is\s+(?:strictly\s+)?(?:confidential|intended\s+solely\s+for)"
    r")"
    r"[\s\S]*$",
    re.MULTILINE,
)


# ---------------------------------------------------------
# PII CONFIGURATION
# ---------------------------------------------------------

def _compile_pii_patterns() -> dict[str, re.Pattern[str]]:
    """Load default and custom PII patterns."""

    patterns = dict(_DEFAULT_PII_PATTERNS)

    raw_patterns = (
        getattr(settings, "PII_PATTERNS", None)
        if settings is not None
        else None
    )

    if isinstance(raw_patterns, dict):
        for key, value in raw_patterns.items():
            tag = str(key).upper()

            try:
                if isinstance(value, re.Pattern):
                    patterns[tag] = value

                elif isinstance(value, str) and value:
                    patterns[tag] = re.compile(value)

            except re.error:
                logger.warning(
                    "Ignoring invalid PII regex for pattern %s",
                    tag,
                )

    return patterns


# ---------------------------------------------------------
# NORMALIZATION HELPERS
# ---------------------------------------------------------

def _to_iso_utc(value: Any) -> Any:
    """Convert datetime values to ISO 8601 UTC."""

    if value is None:
        return None

    if isinstance(value, datetime):
        dt = value

    elif isinstance(value, str):
        cleaned = value.strip()

        if not cleaned:
            return cleaned

        iso_candidate = (
            cleaned[:-1] + "+00:00"
            if cleaned.endswith("Z")
            else cleaned
        )

        try:
            dt = datetime.fromisoformat(iso_candidate)
        except ValueError:
            return cleaned

    else:
        return value

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc).isoformat()


def _normalize_email_or_domain(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()

    return value


def _clone_record(
    record: RawRecord,
    updates: dict[str, Any],
) -> RawRecord:
    """Return a new record without modifying the original."""

    if not updates:
        return record

    if hasattr(record, "model_copy"):
        return record.model_copy(update=updates)

    if dataclasses.is_dataclass(record):
        valid_fields = {
            field.name
            for field in dataclasses.fields(record)
        }

        filtered = {
            key: value
            for key, value in updates.items()
            if key in valid_fields
        }

        return dataclasses.replace(record, **filtered)

    data = {
        key: value
        for key, value in vars(record).items()
        if not key.startswith("_")
    }

    data.update(updates)

    return type(record)(**data)


# ---------------------------------------------------------
# DEDUPLICATION
# ---------------------------------------------------------

def _email_content_hash(record: RawRecord) -> str:
    """Generate a stable hash from normalized email content (subject/sent_at live in record.metadata)."""

    metadata = getattr(record, "metadata", None) or {}

    subject = str(metadata.get("subject") or "").strip().lower()
    sent_at = str(metadata.get("sent_at") or "").strip()
    body = str(getattr(record, "content", "") or "").strip()

    payload = "\n".join((subject, sent_at, body)).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------
# DEDUPLICATION
# ---------------------------------------------------------

def deduplicate(
    records: list[RawRecord],
) -> list[RawRecord]:
    """
    Remove duplicate records.

    Duplicate criteria:
    1. Same (source_type, record_id).
    2. Same email content hash based on subject, sent_at and body.

    Keeps the first occurrence.
    """

    seen_keys: set[tuple[str, str]] = set()
    seen_email_hashes: set[str] = set()

    kept: list[RawRecord] = []
    removed_count = 0

    for record in records:

        source_type = str(
            getattr(record, "source_type", "") or ""
        ).strip().lower()

        record_id = str(
            getattr(record, "record_id", "") or ""
        ).strip()

        key = (source_type, record_id)

        email_hash = None

        if source_type == "email":
            email_hash = _email_content_hash(record)

        duplicate = (
            key in seen_keys
            or (
                email_hash is not None
                and email_hash in seen_email_hashes
            )
        )

        if duplicate:
            removed_count += 1
            continue

        seen_keys.add(key)

        if email_hash is not None:
            seen_email_hashes.add(email_hash)

        kept.append(record)

    logger.info(
        "Deduplicated records: removed %d duplicate(s), kept %d.",
        removed_count,
        len(kept),
    )

    return kept


# ---------------------------------------------------------
# PII AND EMAIL NOISE CLEANING
# ---------------------------------------------------------

def strip_pii_and_noise(text: str) -> str:
    """
    Mask PII and remove email boilerplate.

    Operations:
    - Mask phone numbers, SSNs and card numbers.
    - Remove quoted reply headers and quoted lines.
    - Remove email signatures.
    - Remove confidentiality footers.
    - Collapse excessive blank lines.

    Must be idempotent.
    """

    if not text:
        return ""

    result = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Remove "On ... wrote:" reply chains (including multi-line headers and unprefixed reply bodies).
    result = _QUOTED_REPLY_BLOCK_RE.sub("", result)

    # 2. Remove any remaining ">" quoted lines.
    result = "\n".join(
        line for line in result.split("\n")
        if not re.match(r"^[ \t]*>", line)
    )

    # 3. Remove signature blocks beginning with standalone "--".
    signature_lines: list[str] = []
    for line in result.split("\n"):
        if line.strip() == "--":
            break
        signature_lines.append(line)
    result = "\n".join(signature_lines)

    # 4. Remove confidentiality footers.
    result = _CONFIDENTIALITY_BLOCK_RE.sub("", result)

    # 5. Apply PII masking in deterministic order.
    patterns = _compile_pii_patterns()
    for tag in ("SSN", "CARD", "PHONE"):
        regex = patterns.get(tag)
        if regex is not None:
            result = regex.sub(f"[{tag}]", result)

    for tag, regex in patterns.items():
        if tag in {"SSN", "CARD", "PHONE"}:
            continue
        result = regex.sub(f"[{tag}]", result)

    # 6. Normalize whitespace for idempotency.
    result = re.sub(r"\n{3,}", "\n\n", result)

    return result.strip()


# ---------------------------------------------------------
# RECORD NORMALIZATION
# ---------------------------------------------------------

def _normalize_metadata_value(key: str, value: Any) -> Any:
    """Recursively normalize loader metadata using the record field rules."""
    email_domain_fields = {"email", "sender", "from_addr", "to_addr", "domain", "website"}
    email_list_fields = {"to", "cc", "bcc", "recipients", "emails"}
    date_fields = {
        "sent_at", "received_at", "created_at", "updated_at", "timestamp", "date",
        "start_time", "end_time", "changed_at",
    }
    if isinstance(value, dict):
        return {k: _normalize_metadata_value(str(k), v) for k, v in value.items()}
    if isinstance(value, list):
        items = [_normalize_metadata_value(key, item) for item in value]
        if key in email_list_fields:
            return [item.strip().lower() if isinstance(item, str) else item for item in items]
        return items
    if isinstance(value, tuple):
        return tuple(_normalize_metadata_value(key, item) for item in value)
    if isinstance(value, str):
        value = value.strip()
        if key in email_domain_fields:
            return _normalize_email_or_domain(value)
        if key in date_fields and value:
            return _to_iso_utc(value)
    return value


def normalize_record(record: RawRecord) -> RawRecord:
    """
    Normalize record fields.

    - Dates become ISO 8601 UTC.
    - Email/domain fields become lowercase.
    - String fields are trimmed.
    - Original record remains unchanged.
    """

    updates: dict[str, Any] = {}

    str_fields = (
        "record_id",
        "source_type",
        "subject",
        "body",
        "content",
        "name",
        "title",
    )

    for field in str_fields:
        if hasattr(record, field):
            value = getattr(record, field)

            if isinstance(value, str):
                updates[field] = value.strip()

    email_domain_fields = (
        "email",
        "sender",
        "from_addr",
        "to_addr",
        "domain",
        "website",
    )

    for field in email_domain_fields:
        if hasattr(record, field):
            value = getattr(record, field)

            if isinstance(value, str):
                updates[field] = (
                    _normalize_email_or_domain(value)
                )

    list_fields = (
        "to",
        "cc",
        "bcc",
        "recipients",
        "emails",
    )

    for field in list_fields:
        if hasattr(record, field):
            value = getattr(record, field)

            if isinstance(value, list):
                updates[field] = [
                    item.strip().lower()
                    if isinstance(item, str)
                    else item
                    for item in value
                ]

    date_fields = (
        "sent_at",
        "received_at",
        "created_at",
        "updated_at",
        "timestamp",
        "date",
    )

    for field in date_fields:
        if hasattr(record, field):
            value = getattr(record, field)

            if value is not None:
                updates[field] = _to_iso_utc(value)

    metadata = getattr(record, "metadata", None)
    if isinstance(metadata, dict):
        updates["metadata"] = {
            str(key): _normalize_metadata_value(str(key), value)
            for key, value in metadata.items()
        }

    return _clone_record(record, updates)


# ---------------------------------------------------------
# COMPLETE CLEANING PIPELINE
# ---------------------------------------------------------

def clean_all(
    records: list[RawRecord],
) -> list[RawRecord]:
    """
    Run the complete ingestion cleaning pipeline.

    Order:
    1. Normalize records.
    2. Strip PII and noise from email and meeting content.
    3. Deduplicate records.

    CRM structured fields are not PII-masked.
    """

    cleaned: list[RawRecord] = []

    for record in records:

        norm = normalize_record(record)

        source_type = str(
            getattr(norm, "source_type", "") or ""
        ).strip().lower()

        # Mask only email and meeting content.
        if source_type in {"email", "meeting"}:

            text_updates: dict[str, Any] = {}

            text_fields = (
                "body",
                "subject",
                "content",
                "transcript",
                "notes",
            )

            for field in text_fields:

                if not hasattr(norm, field):
                    continue

                value = getattr(norm, field)

                if isinstance(value, str):
                    text_updates[field] = (
                        strip_pii_and_noise(value)
                    )

            metadata = dict(getattr(norm, "metadata", None) or {})
            for field in (*text_fields, "title", "summary"):
                value = metadata.get(field)
                if isinstance(value, str):
                    metadata[field] = strip_pii_and_noise(value)

            turns = metadata.get("transcript_turns")
            if isinstance(turns, list):
                clean_turns = []
                for turn in turns:
                    if not isinstance(turn, dict):
                        clean_turns.append(turn)
                        continue
                    clean_turn = dict(turn)
                    for field in ("text", "content"):
                        if isinstance(clean_turn.get(field), str):
                            clean_turn[field] = strip_pii_and_noise(clean_turn[field])
                    clean_turns.append(clean_turn)
                metadata["transcript_turns"] = clean_turns

            text_updates["metadata"] = metadata

            if text_updates:
                norm = _clone_record(
                    norm,
                    text_updates,
                )

        cleaned.append(norm)

    # Deduplicate after normalization and masking.
    return deduplicate(cleaned)