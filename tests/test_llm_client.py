import pytest
import requests

from src.llm import client as llm_client
from src.llm.client import _raise_for_provider_status


def test_embeddings_batch_misses_and_cache_repeated_queries(monkeypatch):
    calls = []

    class Vector:
        def __init__(self, value):
            self.value = value

        def tolist(self):
            return self.value

    class Model:
        def encode(self, texts, **_kwargs):
            calls.append(list(texts))
            return [Vector([float(len(text)), 1.0]) for text in texts]

    monkeypatch.setattr(llm_client, "_get_embedder", lambda: Model())
    monkeypatch.setattr(llm_client.llm_config, "get_embedding_model_name", lambda: "test-model")
    llm_client._EMBED_CACHE.clear()

    first = llm_client.embed(["Figma", "Northwind", "Figma"])
    second = llm_client.embed(["Figma"])

    assert calls == [["Figma", "Northwind"]]
    assert first == [[5.0, 1.0], [9.0, 1.0], [5.0, 1.0]]
    assert second == [[5.0, 1.0]]


def test_provider_http_error_includes_safe_provider_message():
    response = requests.Response()
    response.status_code = 403
    response.url = "https://provider.example/chat/completions"
    response._content = (
        b'{"error":{"message":"API key is restricted for this API."}}'
    )

    with pytest.raises(requests.HTTPError, match="API key is restricted for this API") as exc:
        _raise_for_provider_status(response)

    assert exc.value.response is response


def test_provider_http_error_uses_plain_text_body_when_json_is_unavailable():
    response = requests.Response()
    response.status_code = 403
    response.url = "https://provider.example/chat/completions"
    response._content = b"Request blocked by organization policy."

    with pytest.raises(requests.HTTPError, match="blocked by organization policy"):
        _raise_for_provider_status(response)


def test_call_provider_can_return_finish_reason(monkeypatch):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {"content": "partial answer"},
                    "finish_reason": "length",
                }],
            }

    monkeypatch.setattr(llm_client.requests, "post", lambda *_args, **_kwargs: Response())

    result = llm_client._call_provider(
        {"base_url": "https://provider.example/v1", "model": "test", "api_key": "test"},
        [],
        0.1,
        False,
        2500,
        True,
    )

    assert result == ("partial answer", "length")


def test_call_provider_sends_strict_schema_when_configured(monkeypatch):
    captured = {}

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {"content": '{"records": []}'},
                    "finish_reason": "stop",
                }],
            }

    def fake_post(_url, **kwargs):
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    schema = {
        "type": "object",
        "properties": {"records": {"type": "array", "items": {"type": "string"}}},
        "required": ["records"],
        "additionalProperties": False,
    }

    llm_client._call_provider(
        {
            "base_url": "https://provider.example/v1",
            "model": "test",
            "api_key": "test",
            "supports_json_schema": True,
        },
        [],
        0,
        True,
        100,
        response_schema=schema,
    )

    assert captured["json"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_response",
            "strict": True,
            "schema": schema,
        },
    }


def test_call_provider_uses_json_object_mode_without_strict_schema(monkeypatch):
    captured = {}

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {"content": '{"records": []}'},
                    "finish_reason": "stop",
                }],
            }

    def fake_post(_url, **kwargs):
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    llm_client._call_provider(
        {
            "base_url": "https://provider.example/v1",
            "model": "test",
            "api_key": "test",
            "supports_json_mode": True,
            "supports_json_schema": False,
        },
        [],
        0,
        True,
        100,
        response_schema={"type": "object"},
    )

    assert captured["json"]["response_format"] == {"type": "json_object"}


def test_call_provider_falls_back_when_strict_schema_validation_fails(monkeypatch):
    requests_seen = []

    schema_error = requests.Response()
    schema_error.status_code = 400
    schema_error.url = "https://provider.example/v1/chat/completions"
    schema_error._content = (
        b'{"error":{"message":"Failed to validate JSON. Please adjust your prompt."}}'
    )

    success = requests.Response()
    success.status_code = 200
    success.url = "https://provider.example/v1/chat/completions"
    success._content = (
        b'{"choices":[{"message":{"content":"{\\"records\\":[]}"},"finish_reason":"stop"}]}'
    )

    def fake_post(_url, **kwargs):
        requests_seen.append(kwargs["json"]["response_format"])
        return schema_error if len(requests_seen) == 1 else success

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    result = llm_client._call_provider(
        {
            "base_url": "https://provider.example/v1",
            "model": "test",
            "api_key": "test",
            "supports_json_schema": True,
            "supports_json_mode": True,
        },
        [],
        0,
        True,
        100,
        response_schema={"type": "object"},
    )

    assert result == '{"records":[]}'
    assert requests_seen[0]["type"] == "json_schema"
    assert requests_seen[1] == {"type": "json_object"}
