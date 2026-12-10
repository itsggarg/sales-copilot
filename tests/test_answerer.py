import settings
from src.inference import answerer


def test_generate_answer_retries_when_provider_hits_output_limit(monkeypatch):
    monkeypatch.setattr(settings, "ANSWER_MAX_TOKENS", 2500, raising=False)
    monkeypatch.setattr(settings, "ANSWER_RETRY_MAX_TOKENS", 5000, raising=False)
    responses = [("incomplete", "length"), ("complete answer", "stop")]
    calls = []

    def fake_chat(*args, **kwargs):
        calls.append({"kwargs": kwargs, "messages": args[1]})
        return responses.pop(0)

    monkeypatch.setattr(answerer, "chat", fake_chat)

    assert answerer.generate_answer([]) == "complete answer"
    assert [call["kwargs"]["max_tokens"] for call in calls] == [2500, 5000]
    assert all(call["kwargs"]["return_finish_reason"] for call in calls)
    assert "hard output limit is 2500 tokens" in calls[0]["messages"][0]["content"]
    assert "hard output limit is 5000 tokens" in calls[1]["messages"][0]["content"]


def test_generate_answer_marks_response_if_retry_is_still_truncated(monkeypatch):
    monkeypatch.setattr(settings, "ANSWER_MAX_TOKENS", 2500, raising=False)
    monkeypatch.setattr(settings, "ANSWER_RETRY_MAX_TOKENS", 5000, raising=False)
    monkeypatch.setattr(
        answerer,
        "chat",
        lambda *_args, **_kwargs: ("still incomplete", "length"),
    )

    answer = answerer.generate_answer([])

    assert answer.startswith("still incomplete")
    assert "may be incomplete" in answer


def test_generate_structured_answer_validates_contract_and_passes_schema(monkeypatch):
    captured = {}

    def fake_chat_json(role, messages, **kwargs):
        captured.update(role=role, messages=messages, kwargs=kwargs)
        return {
            "answer": "The opportunity stalled over budget.",
            "status": "answered",
            "follow_up_question": "Would a phased option be useful?",
        }

    monkeypatch.setattr(answerer, "chat_json", fake_chat_json)
    result = answerer.generate_structured_answer(
        [{"role": "system", "content": "Answer from evidence."}]
    )

    assert result.answer == "The opportunity stalled over budget."
    assert result.status == "answered"
    assert result.follow_up_question == "Would a phased option be useful?"
    assert captured["role"] == "answer_llm"
    assert "follow_up_question" in captured["kwargs"]["schema_hint"]


def test_generate_structured_answer_retries_invalid_shape_then_fails(monkeypatch):
    monkeypatch.setattr(settings, "ANSWER_SCHEMA_RETRIES", 1, raising=False)
    results = [
        {"answer": "A", "status": "answered"},
        {"answer": "A", "status": "unsupported", "follow_up_question": None},
    ]
    calls = []

    def fake_chat_json(*_args, **_kwargs):
        calls.append(True)
        return results.pop(0)

    monkeypatch.setattr(answerer, "chat_json", fake_chat_json)

    import pytest

    with pytest.raises(ValueError, match="Structured answer must"):
        answerer.generate_structured_answer([])
    assert len(calls) == 2
