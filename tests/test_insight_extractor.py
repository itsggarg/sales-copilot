import pytest

import settings
from schemas import RawRecord
from src.ingestion import insight_extractor


def test_extraction_keeps_only_source_grounded_structured_insights(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_INSIGHT_EXTRACTION", True)
    monkeypatch.setattr(settings, "INSIGHT_EXTRACTION_MAX_CHARS_PER_RECORD", 2000)
    monkeypatch.setattr(settings, "INSIGHT_EXTRACTION_BATCH_SIZE", 2)
    monkeypatch.setattr(settings, "INSIGHT_EXTRACTION_MAX_PER_RECORD", 20)
    record = RawRecord(
        source_type="email",
        source_file="emails/a.jsonl",
        record_id="EM-001",
        content="We decided to delay the launch until the security review is complete.",
        metadata={"subject": "Launch timing", "sent_at": "2026-03-01"},
    )
    captured = {}

    def fake_chat_json(*_args, **kwargs):
        captured.update(kwargs)
        return {
            "records": [{
                "source_id": "source_0",
                "insights": [
                    {
                        "insight_type": "decision",
                        "subject": "Launch",
                        "predicate": "timing",
                        "value": "Delayed until security review",
                        "evidence": "We decided to delay the launch until the security review is complete.",
                        "sentiment": None,
                    },
                    {
                        "insight_type": "fact",
                        "subject": "Launch",
                        "predicate": "date",
                        "value": "April 10",
                        "evidence": "The launch is scheduled for April 10.",
                        "sentiment": None,
                    },
                ],
            }]
        }

    monkeypatch.setattr(insight_extractor, "chat_json", fake_chat_json)

    extracted = insight_extractor.extract_insights(
        [record],
        {"EM-001": {"account_id": "ACC-001", "opportunity_id": "OPP-001"}},
    )

    assert len(extracted) == 1
    assert extracted[0].insight_type == "decision"
    assert extracted[0].account_id == "ACC-001"
    assert extracted[0].opportunity_id == "OPP-001"
    assert extracted[0].occurred_at == "2026-03-01"
    assert captured["response_schema"]["properties"]["records"]["items"][
        "properties"
    ]["source_id"]["enum"] == ["source_0"]
    assert captured["response_schema"]["additionalProperties"] is False


def test_multiple_records_share_an_extraction_request(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_INSIGHT_EXTRACTION", True)
    monkeypatch.setattr(settings, "INSIGHT_EXTRACTION_BATCH_SIZE", 8)
    records = [
        RawRecord(
            source_type="email", source_file="emails/a.jsonl",
            record_id=f"EM-{index}", content="The customer approved the pilot.",
        )
        for index in range(3)
    ]
    calls = []
    monkeypatch.setattr(
        insight_extractor, "chat_json",
        lambda *_args, **_kwargs: calls.append(True) or {
            "records": [
                {"source_id": f"source_{index}", "insights": []}
                for index in range(len(records))
            ]
        },
    )

    assert insight_extractor.extract_insights(records) == []
    assert len(calls) == 1


def test_invalid_model_json_raises_extraction_specific_error(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_INSIGHT_EXTRACTION", True)
    record = RawRecord(
        source_type="email",
        source_file="emails/a.jsonl",
        record_id="EM-002",
        content="The customer approved the pilot.",
    )

    def fail_with_invalid_json(*_args, **_kwargs):
        raise ValueError("empty response")

    monkeypatch.setattr(insight_extractor, "chat_json", fail_with_invalid_json)

    with pytest.raises(
        insight_extractor.InsightExtractionError,
        match="Model response failed for source files",
    ):
        insight_extractor.extract_insights([record])
