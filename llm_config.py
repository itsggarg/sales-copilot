"""Compatibility exports. Edit config.py to change models and providers."""
from config import EMBEDDING, MODELS, PROVIDERS, get_embedding_model_name, get_model_config

__all__ = [
    "EMBEDDING",
    "MODELS",
    "PROVIDERS",
    "get_embedding_model_name",
    "get_model_config",
]
