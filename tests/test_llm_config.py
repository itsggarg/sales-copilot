import pytest

import llm_config


def _configured_cloud_key():
    role_config = llm_config.MODELS["answer_llm"]
    provider = role_config["provider"]
    api_key_env = llm_config.PROVIDERS[provider].get("api_key_env")
    if not api_key_env:
        pytest.skip("The configured answer provider does not require an API key.")
    return provider, api_key_env


def test_cloud_provider_requires_environment_key(monkeypatch):
    _, api_key_env = _configured_cloud_key()
    monkeypatch.delenv(api_key_env, raising=False)

    with pytest.raises(RuntimeError, match=api_key_env):
        llm_config.get_model_config("answer_llm")


def test_cloud_provider_reads_key_from_environment(monkeypatch):
    provider, api_key_env = _configured_cloud_key()
    monkeypatch.setenv(api_key_env, "test-key")

    config = llm_config.get_model_config("answer_llm")

    assert config["api_key"] == "test-key"
    assert config["provider"] == provider


def test_insight_extractor_does_not_require_strict_json_schema(monkeypatch):
    provider = llm_config.MODELS["insight_extractor"]["provider"]
    api_key_env = llm_config.PROVIDERS[provider].get("api_key_env")
    if api_key_env:
        monkeypatch.setenv(api_key_env, "test-key")

    config = llm_config.get_model_config("insight_extractor")

    assert config["supports_json_schema"] is False


def test_ollama_does_not_require_environment_key(monkeypatch):
    monkeypatch.setitem(
        llm_config.PROVIDERS,
        "ollama",
        {"api_key": "not-needed", "base_url": "http://localhost:11434/v1"},
    )
    monkeypatch.setitem(
        llm_config.MODELS,
        "intent_classifier",
        {"provider": "ollama", "model": "local-model"},
    )

    config = llm_config.get_model_config("intent_classifier")
    assert config["api_key"] == "not-needed"
