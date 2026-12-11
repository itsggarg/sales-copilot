import config


def test_gemini_uses_openai_compatible_endpoint():
    assert config.PROVIDERS["gemini"]["base_url"].endswith("/v1beta/openai")


def test_disabled_optional_models_do_not_require_api_keys(monkeypatch):
    monkeypatch.setattr(config, "MODELS", {
        "entity_extractor": {"provider": "gemini", "model": "optional-entity-model"},
        "insight_extractor": {"provider": "gemini", "model": "optional-insight-model"},
    })
    monkeypatch.setattr(config, "USE_LLM_EXTRACTION", False)
    monkeypatch.setattr(config, "ENABLE_INSIGHT_EXTRACTION", False)
    monkeypatch.setenv(config.DECISIONS_API_KEY_ENV, "test-decisions-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    errors, _warnings = config.validate_config()
    assert errors == []

    monkeypatch.setattr(config, "ENABLE_INSIGHT_EXTRACTION", True)
    errors, _warnings = config.validate_config()
    assert any("GEMINI_API_KEY" in error for error in errors)
