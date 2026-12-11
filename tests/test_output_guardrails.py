from types import SimpleNamespace

import settings
from schemas import Entity, GuardrailResult, Relation, RetrievedContext, User
from src.inference import output_guardrails
from src.storage import knowledge_graph


class _DecisionClient:
    def __init__(self, probability):
        self.probability = probability
        self.calls = []

    def noul(self, **kwargs):
        self.calls.append(kwargs)
        return self.probability

    def decide(self, state, questions):
        self.calls.append({"state": state, "questions": questions})
        return {
            question_id: SimpleNamespace(noul=self.probability)
            for question_id in questions
        }


def test_system1_unsupported_claim_uses_probability_of_support(monkeypatch):
    supported = _DecisionClient(0.9)
    monkeypatch.setattr(output_guardrails, "get_client", lambda: supported)
    _access, _action, result = output_guardrails.check_system1_output_batch(
        "The opportunity amount is $500k.",
        RetrievedContext(sql_rows=[{"amount": 500000}]),
        User(user_id="manager", name="Manager", role="manager", allowed_account_ids=["*"]),
    )
    assert result.passed
    assert result.flags == []

    unsupported = _DecisionClient(0.1)
    monkeypatch.setattr(output_guardrails, "get_client", lambda: unsupported)
    _access, _action, result = output_guardrails.check_system1_output_batch(
        "The opportunity amount is $900k.",
        RetrievedContext(sql_rows=[{"amount": 500000}]),
        User(user_id="manager", name="Manager", role="manager", allowed_account_ids=["*"]),
    )
    assert not result.passed
    assert "P_supported=0.10" in result.flags[0]


def test_system1_category_flags_are_not_used_as_answer_claims(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_GROUNDING_CHECK", False)
    monkeypatch.setattr(
        output_guardrails,
        "check_system1_output_batch",
        lambda answer, *_args: (
            GuardrailResult(passed=True, sanitized_text=answer),
            GuardrailResult(
                passed=True, sanitized_text=answer,
                flags=["unsupported_external_action_claim"],
            ),
            GuardrailResult(
                passed=False,
                sanitized_text=answer,
                flags=["unsupported_claim:system1 (P_supported=0.10)"],
            ),
        ),
    )
    monkeypatch.setattr(
        output_guardrails,
        "check_access_policy",
        lambda answer, _user: GuardrailResult(passed=True, sanitized_text=answer),
    )

    answer, flags = output_guardrails.run_output_guardrails(
        "The opportunity is in Negotiation.",
        RetrievedContext(),
        User(user_id="manager", name="Manager", role="manager", allowed_account_ids=["*"]),
    )

    assert answer == "The opportunity is in Negotiation."
    assert "[unverified]" not in answer
    assert "unsupported_claim:system1 (P_supported=0.10)" in flags


def test_output_pii_is_masked_before_system1_and_grounding(monkeypatch):
    client = _DecisionClient(0.9)
    monkeypatch.setattr(output_guardrails, "get_client", lambda: client)
    monkeypatch.setattr(settings, "ENABLE_GROUNDING_CHECK", False)
    user = User(user_id="manager", name="Manager", role="manager", allowed_account_ids=["*"])

    answer, _flags = output_guardrails.run_output_guardrails(
        "The Figma opportunity contact is 123-456-7890.",
        RetrievedContext(),
        user,
    )

    assert "123-456-7890" not in answer
    assert "[PHONE]" in answer
    assert client.calls
    assert all("123-456-7890" not in call["state"] for call in client.calls)


def test_system1_output_checks_use_one_batched_provider_call(monkeypatch):
    knowledge_graph.build_graph(
        [Entity("ACC-001", "account", "Allowed Co", {"domain": "allowed.example"})], []
    )

    class BatchClient:
        def __init__(self):
            self.calls = []

        def decide(self, state, questions):
            self.calls.append((state, questions))
            probabilities = {
                "access_violation": 0.1,
                "external_action": 0.1,
                "unsupported_claim": 0.9,
            }
            return {
                question_id: SimpleNamespace(noul=probabilities[question_id])
                for question_id in questions
            }

    client = BatchClient()
    monkeypatch.setattr(output_guardrails, "get_client", lambda: client)
    user = User(user_id="rep", name="Rep", role="rep", allowed_account_ids=["ACC-001"])

    access, action, claims = output_guardrails.check_system1_output_batch(
        "Allowed Co has an opportunity in Negotiation.", RetrievedContext(), user
    )

    assert access.passed and action.passed and claims.passed
    assert len(client.calls) == 1
    assert set(client.calls[0][1]) == {
        "access_violation", "external_action", "unsupported_claim"
    }


def test_system1_access_check_receives_context_and_name_id_mapping(monkeypatch):
    knowledge_graph.build_graph(
        [Entity("ACC-001", "account", "Allowed Co", {"domain": "allowed.example"})], []
    )
    client = _DecisionClient(0.0)
    monkeypatch.setattr(output_guardrails, "get_client", lambda: client)
    user = User(user_id="rep", name="Rep", role="rep", allowed_account_ids=["ACC-001"])

    result, _action, _claims = output_guardrails.check_system1_output_batch(
        "Allowed Co has an opportunity in Negotiation.",
        RetrievedContext(sql_rows=[{
            "row_type": "opportunity", "name": "Allowed Deal", "opportunity_id": "OPP-001"
        }]),
        user,
    )

    assert result.passed
    state = client.calls[0]["state"]
    assert "Allowed Co (ACC-001)" in state
    assert "Allowed Deal" in state
    assert "ONTOLOGY ENTITIES" in state


def test_conversation_summary_is_not_factual_evidence():
    context = RetrievedContext(
        conversation_summary="Figma amount was $777k per prior chat"
    )

    result = output_guardrails.check_numbers_against_sql(
        "The Figma amount is $777k.", context
    )

    assert not result.passed
    assert result.flags == ["$777k"]
    assert "777" not in output_guardrails._context_text(context)


def test_output_access_policy_blocks_denied_opportunity_ids_and_domains():
    knowledge_graph.build_graph(
        [
            Entity("ACC-001", "account", "Allowed Co", {"domain": "allowed.example"}),
            Entity("ACC-005", "account", "Denied Co", {"domain": "denied.example"}),
            Entity("OPP-005", "opportunity", "Denied Deal", {"account_id": "ACC-005"}),
        ],
        [Relation("OPP-005", "ACC-005", "belongs_to")],
    )
    restricted = User(
        user_id="rep", name="Rep", role="rep", allowed_account_ids=["ACC-001"]
    )

    by_id = output_guardrails.check_access_policy(
        "OPP-005 is Closed Lost.", restricted
    )
    by_domain = output_guardrails.check_access_policy(
        "Their team at denied.example renewed the contract.", restricted
    )
    allowed = output_guardrails.check_access_policy(
        "The team at allowed.example renewed the contract.", restricted
    )

    assert not by_id.passed
    assert not by_domain.passed
    assert allowed.passed
