"""Single source of truth for application, retrieval, model, and provider settings.

Keep credentials in environment variables; edit this file for non-secret configuration.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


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

CHUNK_SIZE_CHARS = 800
CHUNK_OVERLAP_CHARS = 100
TRANSCRIPT_MAX_CHARS = 900
TOP_K_VECTOR = 8
TIME_DECAY_HALF_LIFE_DAYS = 90
PROMPT_TOKEN_BUDGET = 3000
PROMPT_OVERHEAD_TOKENS = 450
FIXED_CONTEXT_SHARE = 0.6
DEDUP_SIMILARITY_THRESHOLD = 90
FUZZY_MATCH_THRESHOLD = 88
OPPORTUNITY_WINDOW_GRACE_DAYS = 14
GRAPH_MAX_NODES = 200
RETRIEVAL_MAX_OPPORTUNITY_ROWS = 25
RETRIEVAL_MAX_TIMELINE_OPPORTUNITIES = 5
RETRIEVAL_MAX_GRAPH_FACTS = 30
RETRIEVAL_GRAPH_DEPTH = 1
RETRIEVAL_MAX_CHUNKS = 16
RETRIEVAL_MAX_DIAGNOSTIC_CHUNKS_PER_OPPORTUNITY = 1
MEMORY_INSIGHT_MAX_RESULTS = 20
MEMORY_INSIGHT_SCAN_LIMIT = 5000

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
ENABLE_TEXT_TO_SQL = True
TEXT_TO_SQL_MAX_ROWS = 100
TEXT_TO_SQL_TIMEOUT_SEC = 3.0

USE_LLM_EXTRACTION = False
ENABLE_INSIGHT_EXTRACTION = True

# Keep extraction calls bounded so model output stays small and easier to validate.
INSIGHT_EXTRACTION_BATCH_SIZE = 1
INSIGHT_EXTRACTION_MAX_CHARS_PER_RECORD = 3000
INSIGHT_EXTRACTION_MAX_TOKENS = 1800
INSIGHT_EXTRACTION_RETRY_MAX_TOKENS = 3000
INSIGHT_EXTRACTION_MAX_PER_RECORD = 4
# If a batch fails, split it in half and retry each half before giving up.
INSIGHT_EXTRACTION_SPLIT_ON_FAILURE = True

ENABLE_GROUNDING_CHECK = True
HALLUCINATION_FILTER_MODE = "warn"

LLM_MAX_RETRIES = 4
LLM_BACKOFF_BASE_SEC = 2.0
LLM_MAX_BACKOFF_SEC = 60.0
LLM_TIMEOUT_SEC = 60.0
LLM_EMBED_BATCH_SIZE = 32
LLM_EMBED_DEVICE = None
ANSWER_MAX_TOKENS = 2500
ANSWER_RETRY_MAX_TOKENS = 5000
ANSWER_SCHEMA_RETRIES = 1
CHAT_SUMMARY_TURNS = 5
CHAT_SUMMARY_MAX_TOKENS = 350
MAX_CHAT_MESSAGE_CHARS = 4000
MAX_HTTP_CONTENT_BYTES = 64 * 1024

SERVER_HOST = "127.0.0.1"
SERVER_PORT = int(os.environ.get("PORT", "5000"))
FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
FLASK_COOKIE_SECURE = os.environ.get("FLASK_COOKIE_SECURE", "").lower() == "true"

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
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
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
    # Keep extraction independent so its provider and model can be tuned separately.
    "insight_extractor": {
        "provider": "gemini",
        "model": "gemini-3.6-flash",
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
    "model": "sentence-transformers/all-MiniLM-L6-v2",
}


def get_model_config(role: str) -> dict:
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
                f"Set the {api_key_env} environment variable."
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
] + ["get_model_config", "get_embedding_model_name"]