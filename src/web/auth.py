"""Local authentication helpers for the sample web application."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any


_HASH_ALGORITHM = "pbkdf2_sha256"
_HASH_ITERATIONS = 600_000
_SALT_BYTES = 16


def _configured_user_ids(users_path: Path) -> list[str]:
    try:
        document = json.loads(users_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to read configured users from {users_path}") from exc

    users = document.get("users", []) if isinstance(document, dict) else document
    if not isinstance(users, list):
        raise ValueError(f"Expected a list of users in {users_path}")
    user_ids = [str(user.get("user_id", "")).strip() for user in users if isinstance(user, dict)]
    if any(not user_id for user_id in user_ids) or len(set(user_ids)) != len(user_ids):
        raise ValueError(f"Configured user IDs must be non-empty and unique in {users_path}")
    return user_ids


def _password_hash(password: str, salt: bytes, iterations: int = _HASH_ITERATIONS) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return digest.hex()


def _new_credential(user_id: str) -> dict[str, Any]:
    salt = secrets.token_bytes(_SALT_BYTES)
    return {
        "algorithm": _HASH_ALGORITHM,
        "iterations": _HASH_ITERATIONS,
        "salt": salt.hex(),
        "password_hash": _password_hash(user_id, salt),
    }


def _write_credentials(path: Path, credentials: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"users": credentials}, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ensure_credentials(users_path: Path, credentials_path: Path) -> None:
    """Create hashed demo credentials for configured users, preserving existing hashes."""
    user_ids = _configured_user_ids(users_path)
    credentials: dict[str, Any] = {}
    if credentials_path.exists():
        try:
            data = json.loads(credentials_path.read_text(encoding="utf-8"))
            credentials = data["users"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Credential store is invalid: {credentials_path}") from exc
        if not isinstance(credentials, dict):
            raise ValueError(f"Expected a user map in {credentials_path}")

    changed = False
    for user_id in user_ids:
        if user_id not in credentials:
            credentials[user_id] = _new_credential(user_id)
            changed = True
    if changed:
        _write_credentials(credentials_path, credentials)


def verify_credentials(user_id: str, password: str, credentials_path: Path) -> bool:
    """Verify a password against its salted hash; initial demo passwords equal user IDs."""
    try:
        data = json.loads(credentials_path.read_text(encoding="utf-8"))
        credential = data.get("users", {}).get(user_id)
    except (OSError, json.JSONDecodeError, AttributeError):
        raise RuntimeError(f"Unable to read credential store: {credentials_path}")

    if not isinstance(password, str) or len(password) > 1024:
        return False
    if not isinstance(credential, dict) or credential.get("algorithm") != _HASH_ALGORITHM:
        dummy = _password_hash(password, bytes(_SALT_BYTES))
        hmac.compare_digest(dummy, "0" * len(dummy))
        return False
    try:
        salt = bytes.fromhex(credential["salt"])
        iterations = int(credential["iterations"])
        expected = str(credential["password_hash"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Malformed credential entry for user {user_id!r}")
    if len(salt) != _SALT_BYTES or iterations < 100_000:
        raise ValueError(f"Invalid credential parameters for user {user_id!r}")
    actual = _password_hash(password, salt, iterations)
    return hmac.compare_digest(actual, expected)
