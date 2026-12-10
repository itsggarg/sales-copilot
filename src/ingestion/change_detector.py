"""Detect which raw files changed since the last refresh (drives incremental refresh).

manifest.json shape:
{"last_refresh": "<iso>", "files": {"crm/opportunities.csv": {"hash": "<sha256>", "ingested_at": "<iso>"}, ...}}
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import settings
from schemas import ChangeSet

EXCLUDED_FILES = {"users.json"}
IGNORED_SUFFIXES = {".tmp", ".bak", ".swp", ".DS_Store"}


def compute_file_hash(path: Path) -> str:
    """Return the sha256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict:
    """Read settings.MANIFEST_PATH. Returns {"last_refresh": None, "files": {}} if it does not exist."""
    manifest_path = Path(settings.MANIFEST_PATH)
    if not manifest_path.exists():
        return {"last_refresh": None, "files": {}}

    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        return {"last_refresh": None, "files": {}}

    data.setdefault("last_refresh", None)
    if not isinstance(data.get("files"), dict):
        data["files"] = {}
    return data


def save_manifest(manifest: dict) -> None:
    """Write the manifest atomically (write temp file, then rename)."""
    manifest_path = Path(settings.MANIFEST_PATH)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{manifest_path.name}.",
        suffix=".tmp",
        dir=manifest_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, manifest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def list_raw_files(raw_dir: Path) -> list[str]:
    """Return all ingestible files under raw_dir as paths relative to raw_dir (excludes users.json)."""
    root = Path(raw_dir)
    if not root.exists():
        return []

    rel_paths: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.name.startswith("."):
            continue
        if path.suffix in IGNORED_SUFFIXES:
            continue

        rel_posix = path.relative_to(root).as_posix()
        if rel_posix in EXCLUDED_FILES or path.name in EXCLUDED_FILES:
            continue

        rel_paths.append(rel_posix)

    return sorted(rel_paths)


def detect_changes(raw_dir: Path) -> ChangeSet:
    """Compare current file hashes with the manifest.

    new = on disk, not in manifest; modified = hash differs; deleted = in manifest, not on disk.
    """
    root = Path(raw_dir)
    manifest = load_manifest()
    tracked_files: dict = manifest.get("files", {})

    current_files = list_raw_files(root)
    current_set = set(current_files)
    manifest_set = set(tracked_files.keys())

    new_files: list[str] = []
    modified_files: list[str] = []

    for rel_path in current_files:
        entry = tracked_files.get(rel_path)
        if not isinstance(entry, dict) or "hash" not in entry:
            new_files.append(rel_path)
            continue

        current_hash = compute_file_hash(root / rel_path)
        if current_hash != entry["hash"]:
            modified_files.append(rel_path)

    deleted_files = sorted(manifest_set - current_set)

    return ChangeSet(
        new=new_files,
        modified=modified_files,
        deleted=deleted_files,
    )