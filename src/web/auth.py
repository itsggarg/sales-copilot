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


def _new_credential(password: str) -> dict[str, Any]:
    salt = secrets.token_bytes(_SALT_BYTES)
    return {
        "version": 2,
        "algorithm": _HASH_ALGORITHM,
        "iterations": _HASH_ITERATIONS,
        "salt": salt.hex(),
        "password_hash": _password_hash(password, salt),
    }


def _is_predictable_credential(user_id: str, credential: Any) -> bool:
    """Detect credentials created by the old password=user_id demo behavior."""
    if not isinstance(credential, dict):
        return False
    try:
        if int(credential.get("version", 1)) >= 2:
            return False
        salt = bytes.fromhex(credential["salt"])
        iterations = int(credential["iterations"])
        expected = str(credential["password_hash"])
    except (KeyError, TypeError, ValueError):
        return False
    predictable = _password_hash(user_id, salt, iterations)
    return hmac.compare_digest(predictable, expected)


def _write_credentials(path: Path, credentials: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"users": credentials}, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ensure_credentials(
    users_path: Path,
    credentials_path: Path,
    bootstrap_password: str | None = None,
) -> dict[str, str]:
    """Create non-predictable credentials and rotate legacy password=user_id entries.

    Returns plaintext passwords only for newly generated credentials so the local
    startup entry point can show them once to the operator. Existing strong hashes
    are preserved. Set WEB_BOOTSTRAP_PASSWORD for repeatable local provisioning.
    """
    if bootstrap_password is not None and len(bootstrap_password) < 12:
        raise ValueError("WEB_BOOTSTRAP_PASSWORD must contain at least 12 characters.")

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

    generated: dict[str, str] = {}
    changed = False
    for user_id in user_ids:
        needs_password = user_id not in credentials or _is_predictable_credential(
            user_id, credentials[user_id]
        )
        if not needs_password:
            continue
        password = bootstrap_password or secrets.token_urlsafe(24)
        credentials[user_id] = _new_credential(password)
        if not bootstrap_password:
            generated[user_id] = password
        changed = True
    if changed:
        _write_credentials(credentials_path, credentials)
    return generated


def verify_credentials(user_id: str, password: str, credentials_path: Path) -> bool:
    """Verify a password against its salted, non-predictable bootstrap hash."""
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
