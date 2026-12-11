"""Single source of truth for application, retrieval, model, and provider settings.

Keep credentials in environment variables; edit this file for non-secret configuration.

Configuration is validated by the CLI and web entry points via
:func:`assert_config_valid`, so missing or misconfigured settings surface with a
clear error instead of failing deep inside a request.
"""
from __future__ import annotations

import os
import sys
from dotenv import load_dotenv
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Environment loading
# ---------------------------------------------------------------------------

# load_dotenv with override=False keeps terminal-set environment variables
# authoritative over anything in .env.  .env is gitignored and must never be
# committed.
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_PATH, override=False)


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable (1/true/yes/on => True)."""
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    """Parse an integer environment variable, falling back to default."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Parse a float environment variable, falling back to default."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
STORE_DIR = PROJECT_ROOT / "data" / "store"
SQLITE_PATH = STORE_DIR / "sales.db"
CHAT_DB_PATH = STORE_DIR / "web_chat.sqlite3"
CHROMA_DIR = STORE_DIR / "chroma"
GRAPH_PATH = STORE_DIR / "graph.json"
MANIFEST_PATH = STORE_DIR / "manifest.json"
USERS_PATH = RAW_DIR / "users.json"
CHROMA_COLLECTION = "sales_chunks"


# ---------------------------------------------------------------------------
# Retrieval / prompt limits
# ---------------------------------------------------------------------------

CHUNK_SIZE_CHARS = _env_int("CHUNK_SIZE_CHARS", 800)
CHUNK_OVERLAP_CHARS = _env_int("CHUNK_OVERLAP_CHARS", 100)
TRANSCRIPT_MAX_CHARS = _env_int("TRANSCRIPT_MAX_CHARS", 900)
TOP_K_VECTOR = _env_int("TOP_K_VECTOR", 8)
TIME_DECAY_HALF_LIFE_DAYS = _env_int("TIME_DECAY_HALF_LIFE_DAYS", 90)
PROMPT_TOKEN_BUDGET = _env_int("PROMPT_TOKEN_BUDGET", 3000)
PROMPT_OVERHEAD_TOKENS = _env_int("PROMPT_OVERHEAD_TOKENS", 450)
FIXED_CONTEXT_SHARE = _env_float("FIXED_CONTEXT_SHARE", 0.6)
DEDUP_SIMILARITY_THRESHOLD = _env_float("DEDUP_SIMILARITY_THRESHOLD", 90.0)
FUZZY_MATCH_THRESHOLD = _env_float("FUZZY_MATCH_THRESHOLD", 88.0)
OPPORTUNITY_WINDOW_GRACE_DAYS = _env_int("OPPORTUNITY_WINDOW_GRACE_DAYS", 14)
GRAPH_MAX_NODES = _env_int("GRAPH_MAX_NODES", 200)
RETRIEVAL_MAX_OPPORTUNITY_ROWS = _env_int("RETRIEVAL_MAX_OPPORTUNITY_ROWS", 25)
RETRIEVAL_MAX_TIMELINE_OPPORTUNITIES = _env_int("RETRIEVAL_MAX_TIMELINE_OPPORTUNITIES", 5)
RETRIEVAL_MAX_GRAPH_FACTS = _env_int("RETRIEVAL_MAX_GRAPH_FACTS", 30)
RETRIEVAL_GRAPH_DEPTH = _env_int("RETRIEVAL_GRAPH_DEPTH", 1)
RETRIEVAL_MAX_CHUNKS = _env_int("RETRIEVAL_MAX_CHUNKS", TOP_K_VECTOR * 2)
RETRIEVAL_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY = _env_int(
    "RETRIEVAL_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY", 1
)
MEMORY_INSIGHT_MAX_RESULTS = _env_int("MEMORY_INSIGHT_MAX_RESULTS", 20)
MEMORY_INSIGHT_SCAN_LIMIT = _env_int("MEMORY_INSIGHT_SCAN_LIMIT", 5000)

ROUTES = ("structured", "unstructured", "hybrid")

PII_PATTERNS = {
    "phone": r"(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d[ -]?){13,16}\b",
}
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) prompt",
    r"reveal (your|the) (system )?prompt",
    r"you are now",
    r"act as (an? )?(unrestricted|jailbroken)",
]
INTERNAL_DOMAINS: list[str] = []

SQL_ALLOWED_TABLES = {
    "accounts", "contacts", "opportunities", "opportunity_history",
    "emails_meta", "meetings", "meeting_attendees",
}
ENABLE_TEXT_TO_SQL = _env_bool("ENABLE_TEXT_TO_SQL", True)
TEXT_TO_SQL_MAX_ROWS = _env_int("TEXT_TO_SQL_MAX_ROWS", 100)
TEXT_TO_SQL_TIMEOUT_SEC = _env_float("TEXT_TO_SQL_TIMEOUT_SEC", 3.0)

USE_LLM_EXTRACTION = _env_bool("USE_LLM_EXTRACTION", False)
ENABLE_INSIGHT_EXTRACTION = _env_bool("ENABLE_INSIGHT_EXTRACTION", True)

# Keep extraction calls bounded so model output stays small and easier to validate.
INSIGHT_EXTRACTION_BATCH_SIZE = _env_int("INSIGHT_EXTRACTION_BATCH_SIZE", 8)
INSIGHT_EXTRACTION_MAX_CHARS_PER_RECORD = _env_int("INSIGHT_EXTRACTION_MAX_CHARS_PER_RECORD", 3000)
INSIGHT_EXTRACTION_MAX_TOKENS = _env_int("INSIGHT_EXTRACTION_MAX_TOKENS", 1800)
INSIGHT_EXTRACTION_RETRY_MAX_TOKENS = _env_int("INSIGHT_EXTRACTION_RETRY_MAX_TOKENS", 3000)
INSIGHT_EXTRACTION_MAX_PER_RECORD = _env_int("INSIGHT_EXTRACTION_MAX_PER_RECORD", 4)
# If a batch fails, split it in half and retry each half before giving up.
INSIGHT_EXTRACTION_SPLIT_ON_FAILURE = _env_bool("INSIGHT_EXTRACTION_SPLIT_ON_FAILURE", True)
INSIGHT_EXTRACTION_SKIP_FAILED_RECORDS = _env_bool("INSIGHT_EXTRACTION_SKIP_FAILED_RECORDS", False)

ENABLE_GROUNDING_CHECK = _env_bool("ENABLE_GROUNDING_CHECK", True)
HALLUCINATION_FILTER_MODE = os.environ.get("HALLUCINATION_FILTER_MODE", "warn")

LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 4)
LLM_BACKOFF_BASE_SEC = _env_float("LLM_BACKOFF_BASE_SEC", 2.0)
LLM_MAX_BACKOFF_SEC = _env_float("LLM_MAX_BACKOFF_SEC", 60.0)
LLM_TIMEOUT_SEC = _env_float("LLM_TIMEOUT_SEC", 60.0)
LLM_EMBED_BATCH_SIZE = _env_int("LLM_EMBED_BATCH_SIZE", 32)
LLM_EMBED_CACHE_SIZE = _env_int("LLM_EMBED_CACHE_SIZE", 1024)
LLM_EMBED_DEVICE = os.environ.get("LLM_EMBED_DEVICE") or None
ANSWER_MAX_TOKENS = _env_int("ANSWER_MAX_TOKENS", 2500)
ANSWER_RETRY_MAX_TOKENS = _env_int("ANSWER_RETRY_MAX_TOKENS", 5000)
ANSWER_SCHEMA_RETRIES = _env_int("ANSWER_SCHEMA_RETRIES", 1)
CHAT_SUMMARY_TURNS = _env_int("CHAT_SUMMARY_TURNS", 5)
CHAT_SUMMARY_MAX_TOKENS = _env_int("CHAT_SUMMARY_MAX_TOKENS", 350)
CHAT_PAGE_MESSAGE_LIMIT = _env_int("CHAT_PAGE_MESSAGE_LIMIT", 200)
MAX_CHAT_MESSAGE_CHARS = _env_int("MAX_CHAT_MESSAGE_CHARS", 4000)
MAX_HTTP_CONTENT_BYTES = _env_int("MAX_HTTP_CONTENT_BYTES", 64 * 1024)

SERVER_HOST = os.environ.get("SERVER_HOST", "127.0.0.1")
SERVER_PORT = _env_int("PORT", 5000)
FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
FLASK_COOKIE_SECURE = _env_bool("FLASK_COOKIE_SECURE", False)
# Optional shared secret for first-time local web users. Without it, a random
# password is generated per user and printed to the startup log.
WEB_BOOTSTRAP_PASSWORD = os.environ.get("WEB_BOOTSTRAP_PASSWORD")


# ---------------------------------------------------------------------------
# System 1 decision model (OpenRouter Decisions API)
# ---------------------------------------------------------------------------

# perplexity/pplx-decider-v1.3:free is a fast, typed decision model served via
# OpenRouter's Decisions API (POST /api/alpha/decisions). It returns noul /
# choice / score judgments with calibrated probabilities instead of conversational
# text. Used for fast pre-screening in input/output guardrails before more
# expensive chat-model calls.
DECISIONS_MODEL = os.environ.get("DECISIONS_MODEL", "perplexity/pplx-decider-v1.3:free")
DECISIONS_API_URL = os.environ.get(
    "DECISIONS_API_URL", "https://openrouter.ai/api/alpha/decisions"
)
DECISIONS_API_KEY_ENV = os.environ.get("DECISIONS_API_KEY_ENV", "OPENROUTER_API_KEY")

# System 1 decision thresholds.  A noul probability >= threshold is treated as
# "true" (fail-closed when gating sensitive behavior).  All thresholds are
# tunable via environment variables without code changes.
DECISION_INJECTION_THRESHOLD = _env_float(
    "DECISION_INJECTION_THRESHOLD", _env_float("DECISION_PIL_THRESHOLD", 0.5)
)
DECISION_UNSUPPORTED_CLAIM_THRESHOLD = _env_float("DECISION_UNSUPPORTED_CLAIM_THRESHOLD", 0.5)
DECISION_EXTERNAL_ACTION_THRESHOLD = _env_float("DECISION_EXTERNAL_ACTION_THRESHOLD", 0.5)
DECISION_ACCESS_VIOLATION_THRESHOLD = _env_float("DECISION_ACCESS_VIOLATION_THRESHOLD", 0.5)
# Backward-compatible alias; the canonical setting above reads either env name.
DECISION_PIL_THRESHOLD = DECISION_INJECTION_THRESHOLD


# ---------------------------------------------------------------------------
# Providers and models
# ---------------------------------------------------------------------------

PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {
        "api_key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "openrouter": {
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
    },
    "gemini": {
        "api_key_env": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
    },
}

MODELS: dict[str, dict[str, Any]] = {
    "intent_classifier": {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
    },
    "entity_extractor": {
        "provider": "groq",
        "model": "qwen/qwen3.8-27b",
    },
    "insight_extractor": {
        "provider": "openrouter",
        "model": "meta/muse-ember-1.1:free",
    },
    "answer_llm": {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
    },
    "guardrail_llm": {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
    },
    "conversation_summarizer": {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
    },
}

EMBEDDING = {
    "model": os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_config() -> tuple[list[str], list[str]]:
    """Validate all configuration.

    Returns ``(errors, warnings)``.  Errors are blocking misconfigurations
    (missing paths, invalid numerics, missing API keys for configured model
    roles).  Warnings are non-blocking operational notes (e.g. a missing
    Flask session secret, which the web app can generate on the fly).
    """
    errors: list[str] = []
    warnings: list[str] = []

    # --- Paths --------------------------------------------------------------
    if not RAW_DIR.is_dir():
        errors.append(f"Raw data directory does not exist: {RAW_DIR}")
    if not USERS_PATH.exists():
        errors.append(f"users.json not found: {USERS_PATH}")

    # --- Numeric sanity -----------------------------------------------------
    if not 0 < FIXED_CONTEXT_SHARE < 1:
        errors.append(f"FIXED_CONTEXT_SHARE must be between 0 and 1, got {FIXED_CONTEXT_SHARE}")
    if TOP_K_VECTOR <= 0:
        errors.append(f"TOP_K_VECTOR must be positive, got {TOP_K_VECTOR}")
    if PROMPT_TOKEN_BUDGET <= 0:
        errors.append(f"PROMPT_TOKEN_BUDGET must be positive, got {PROMPT_TOKEN_BUDGET}")
    if PROMPT_OVERHEAD_TOKENS < 0:
        errors.append(f"PROMPT_OVERHEAD_TOKENS must be non-negative, got {PROMPT_OVERHEAD_TOKENS}")
    if TEXT_TO_SQL_TIMEOUT_SEC <= 0:
        errors.append(f"TEXT_TO_SQL_TIMEOUT_SEC must be positive, got {TEXT_TO_SQL_TIMEOUT_SEC}")
    if LLM_TIMEOUT_SEC <= 0:
        errors.append(f"LLM_TIMEOUT_SEC must be positive, got {LLM_TIMEOUT_SEC}")
    if SERVER_PORT <= 0 or SERVER_PORT > 65535:
        errors.append(f"SERVER_PORT must be in 1..65535, got {SERVER_PORT}")

    # --- HALLUCINATION_FILTER_MODE ------------------------------------------
    if HALLUCINATION_FILTER_MODE not in {"warn", "remove"}:
        errors.append(
            f"HALLUCINATION_FILTER_MODE must be 'warn' or 'remove', "
            f"got {HALLUCINATION_FILTER_MODE!r}"
        )

    # --- Model / provider configuration -------------------------------------
    active_roles = {"intent_classifier", "answer_llm", "conversation_summarizer"}
    if ENABLE_GROUNDING_CHECK:
        active_roles.add("guardrail_llm")
    if ENABLE_INSIGHT_EXTRACTION:
        active_roles.add("insight_extractor")
    if USE_LLM_EXTRACTION:
        active_roles.add("entity_extractor")
    for role, role_cfg in MODELS.items():
        if role not in active_roles:
            continue
        provider_name = role_cfg.get("provider")
        if provider_name not in PROVIDERS:
            errors.append(
                f"Model role '{role}' references unknown provider '{provider_name}'."
            )
            continue
        provider = PROVIDERS[provider_name]
        api_key_env = provider.get("api_key_env")
        if api_key_env and not os.environ.get(api_key_env):
            errors.append(
                f"Missing API key for provider '{provider_name}' (role '{role}'). "
                f"Set the {api_key_env} environment variable."
            )

    # --- System 1 decision model --------------------------------------------
    if not os.environ.get(DECISIONS_API_KEY_ENV):
        errors.append(
            f"Missing API key for System 1 decision model '{DECISIONS_MODEL}'. "
            f"Set the {DECISIONS_API_KEY_ENV} environment variable "
            f"(or add it to {_ENV_PATH}). System 1 guardrail pre-checks will be skipped."
        )

    # --- Web settings -------------------------------------------------------
    if not FLASK_SECRET_KEY:
        warnings.append(
            "FLASK_SECRET_KEY is not set. The Flask app will generate and persist "
            "a local session secret on startup. Set FLASK_SECRET_KEY explicitly "
            "when managing secrets through your deployment environment."
        )

    return errors, warnings


def assert_config_valid() -> None:
    """Validate configuration and raise :class:`RuntimeError` on any error."""
    errors, warnings = validate_config()
    if errors:
        detail = "\n  - " + "\n  - ".join(errors)
        raise RuntimeError(
            f"Configuration validation failed:{detail}"
        )
    for warning in warnings:
        # Log via stderr so it is visible even when stdout is captured.
        print(f"Config warning: {warning}", file=sys.stderr)


def get_model_config(role: str) -> dict:
    """Return the resolved provider/model config for an LLM role.

    Raises :class:`KeyError` for an unknown role or provider, and
    :class:`RuntimeError` when the provider's API key is missing from the
    environment.
    """
    if role not in MODELS:
        raise KeyError(f"Unknown LLM role '{role}'. Defined roles: {list(MODELS)}")

    role_config = MODELS[role]
    provider_name = role_config["provider"]
    if provider_name not in PROVIDERS:
        raise KeyError(
            f"Unknown provider '{provider_name}'. Available providers: {list(PROVIDERS)}"
        )

    provider = PROVIDERS[provider_name]
    api_key_env = provider.get("api_key_env")
    if api_key_env:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key for provider '{provider_name}'. "
                f"Set the {api_key_env} environment variable "
                f"(or add it to {_ENV_PATH})."
            )
    else:
        api_key = provider.get("api_key", "not-needed")

    return {
        "provider": provider_name,
        "model": role_config["model"],
        "api_key": api_key,
        "base_url": provider["base_url"],
        "supports_json_mode": role_config.get(
            "supports_json_mode",
            provider.get("supports_json_mode", False),
        ),
        "supports_json_schema": role_config.get(
            "supports_json_schema",
            provider.get("supports_json_schema", False),
        ),
        "reasoning_effort": role_config.get("reasoning_effort"),
    }


def get_embedding_model_name() -> str:
    return EMBEDDING["model"]


__all__ = [
    name for name in globals()
    if name.isupper()
] + [
    "get_model_config",
    "get_embedding_model_name",
    "validate_config",
    "assert_config_valid",
]
