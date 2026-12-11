from schemas import RetrievedContext, User
from src.inference.output_guardrails import run_output_guardrails
from src.pipelines import query_pipeline
from src.query import input_guardrails
from src.query.domain_guardrails import (
    DOMAIN_REJECTION_MESSAGE,
    check_output_relevance,
)


def test_injection_check_uses_canonical_threshold(monkeypatch):
    class Client:
        def noul(self, **_kwargs):
            return 0.7

    monkeypatch.setattr(input_guardrails, "get_client", lambda: Client())
    monkeypatch.setattr(input_guardrails.settings, "DECISION_INJECTION_THRESHOLD", 0.9)
    monkeypatch.setattr(input_guardrails.settings, "DECISION_PIL_THRESHOLD", 0.1)

    assert input_guardrails.check_prompt_injection_system1("Show opportunities").passed


def test_calculator_request_is_blocked_before_query_planning(monkeypatch):
    monkeypatch.setattr(query_pipeline, "ensure_store_ready", lambda: True)
    monkeypatch.setattr(input_guardrails, "get_client", lambda: None)
    monkeypatch.setattr(input_guardrails, "ontology_entity_ids", lambda _text: [])

    def must_not_route(*_args, **_kwargs):
        raise AssertionError("An off-topic request must not reach routing or answer generation")

    monkeypatch.setattr(query_pipeline, "build_query_plan", must_not_route)
    result = query_pipeline.answer_query("Build me a calculator", "alice")

    assert result.structured_response["status"] == "blocked"
    assert DOMAIN_REJECTION_MESSAGE in result.answer
    assert "out_of_domain" in result.guardrail_flags


def test_ontology_and_sales_vocabulary_allow_relevant_requests(monkeypatch):
    monkeypatch.setattr(input_guardrails, "get_client", lambda: None)
    manager = User(user_id="manager", name="Manager", role="manager", allowed_account_ids=["*"])

    monkeypatch.setattr(input_guardrails, "ontology_entity_ids", lambda _text: ["ACC-001"])
    assert input_guardrails.run_input_guardrails("What changed at Figma?", manager).passed

    monkeypatch.setattr(input_guardrails, "ontology_entity_ids", lambda _text: [])
    assert input_guardrails.run_input_guardrails("Show all open opportunities", manager).passed


def test_generated_calculator_answer_is_rejected():
    result = check_output_relevance(
        "Here is Python code for a calculator:\n```python\nprint(1 + 1)\n```"
    )

    assert not result.passed
    assert result.sanitized_text == DOMAIN_REJECTION_MESSAGE
    assert result.flags == ["out_of_domain:output"]


def test_sales_lessons_with_program_window_are_not_misclassified_as_coding():
    answer = (
        "Closed-lost lessons: the Peregrine deal stalled because export-control "
        "review extended beyond program window. Prepare compliance documentation "
        "early and align the next pilot's budget and success metrics."
    )

    result = check_output_relevance(answer)

    assert result.passed
    assert result.sanitized_text == answer


def test_explicit_software_task_is_still_rejected():
    result = check_output_relevance(
        "Write Python code for a function that calculates interest."
    )

    assert not result.passed
    assert result.flags == ["out_of_domain:output"]


def test_output_guardrails_return_domain_rejection_without_provider_calls(monkeypatch):
    monkeypatch.setattr(
        "src.inference.output_guardrails.get_client",
        lambda: (_ for _ in ()).throw(AssertionError("Decision provider must not be called")),
    )
    answer, flags = run_output_guardrails(
        "Build this calculator in Python",
        RetrievedContext(),
        User(user_id="manager", name="Manager", role="manager", allowed_account_ids=["*"]),
    )

    assert answer == DOMAIN_REJECTION_MESSAGE
    assert flags == ["out_of_domain:output"]
