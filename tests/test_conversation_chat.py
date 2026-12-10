from types import SimpleNamespace

import settings
from main import cmd_chat
from schemas import (
    AnswerResult,
    Chunk,
    GuardrailResult,
    QueryPlan,
    RetrievedContext,
    StructuredAnswer,
    User,
)
from src.inference import conversation_summarizer
from src.pipelines import query_pipeline
from src.query import intent_router
from src.query.prompt_builder import build_prompt
from src.query.synthesizer import synthesize


def test_summarizer_uses_only_the_latest_five_exchanges(monkeypatch):
    captured = {}
    turns = [
        {"user": f"question {index}", "assistant": f"answer {index}"}
        for index in range(6)
    ]

    def fake_chat(role, messages, **kwargs):
        captured.update(role=role, messages=messages, kwargs=kwargs)
        return "Latest topic: Figma renewal."

    monkeypatch.setattr(conversation_summarizer, "chat", fake_chat)
    monkeypatch.setattr(settings, "CHAT_SUMMARY_TURNS", 5)

    summary = conversation_summarizer.summarize_recent_conversation(turns)
    exchange_text = captured["messages"][1]["content"]

    assert summary == "Latest topic: Figma renewal."
    assert captured["role"] == "conversation_summarizer"
    assert "question 0" not in exchange_text
    assert "question 1" in exchange_text
    assert "answer 5" in exchange_text


def test_memory_filter_uses_retrieved_context_and_drops_duplicated_summary_facts(monkeypatch):
    captured = {}

    def fake_chat_json(_role, messages, **kwargs):
        captured.update(messages=messages, kwargs=kwargs)
        return {
            "summary": (
                "The budget ceiling is $350k. "
                "The customer prefers a phased rollout."
            )
        }

    monkeypatch.setattr(conversation_summarizer, "chat_json", fake_chat_json)
    context = RetrievedContext(
        graph_facts=["Figma opportunity OPP-001"],
        chunks=[Chunk(
            chunk_id="chunk-1",
            text="The budget ceiling is $350k.",
            source_type="email",
            source_file="emails/emails.jsonl",
            source_record_id="EM-1",
        )],
    )

    result = conversation_summarizer.filter_summary_for_query(
        "What approach did the customer prefer?",
        "The budget ceiling is $350k. The customer prefers a phased rollout.",
        context,
    )

    assert result == "The customer prefers a phased rollout."
    memory_prompt = captured["messages"][1]["content"]
    assert "<current_question>" in memory_prompt
    assert "<memory_candidate>" in memory_prompt
    assert "The budget ceiling is $350k." in memory_prompt
    assert "already stated or clearly implied" in captured["messages"][0]["content"]


def test_query_pipeline_filters_memory_after_retrieval_before_prompt(monkeypatch):
    events = []
    user = User("alice", "Alice", "rep", ["ACC-001"])
    context = RetrievedContext(graph_facts=["Current evidence"])
    plan = QueryPlan(
        query="Follow up?",
        route="hybrid",
        account_ids=["ACC-001"],
        conversation_summary="Raw history summary",
    )

    monkeypatch.setattr(query_pipeline, "ensure_store_ready", lambda: True)
    monkeypatch.setattr(query_pipeline, "load_user", lambda _user_id: user)
    monkeypatch.setattr(
        query_pipeline,
        "run_input_guardrails",
        lambda query, _user: GuardrailResult(passed=True, sanitized_text=query),
    )
    monkeypatch.setattr(query_pipeline, "build_query_plan", lambda *_args, **_kwargs: plan)

    def retrieve(_plan):
        events.append("retrieve")
        return context

    def filter_memory(query, summary, retrieved):
        events.append("filter")
        assert query == "Follow up?"
        assert summary == "Raw history summary"
        assert retrieved.graph_facts == ["Current evidence"]
        return "Relevant, unique memory"

    monkeypatch.setattr(query_pipeline, "retrieve", retrieve)
    monkeypatch.setattr(query_pipeline, "synthesize", lambda retrieved: retrieved)
    monkeypatch.setattr(query_pipeline, "filter_summary_for_query", filter_memory)

    def build_prompt(_query, prompt_context):
        events.append("prompt")
        assert prompt_context.conversation_summary == "Relevant, unique memory"
        return [{"role": "user", "content": "prompt"}]

    monkeypatch.setattr(query_pipeline, "build_prompt", build_prompt)
    monkeypatch.setattr(query_pipeline, "format_sources", lambda _context: [])
    monkeypatch.setattr(
        query_pipeline,
        "generate_structured_answer",
        lambda _messages: StructuredAnswer(answer="response", status="answered"),
    )
    monkeypatch.setattr(
        query_pipeline,
        "run_output_guardrails",
        lambda answer, *_args, **_kwargs: (answer, []),
    )

    result = query_pipeline.answer_query(
        "Follow up?",
        "alice",
        conversation_summary="Raw history summary",
    )

    assert result.answer == "response"
    assert events == ["retrieve", "filter", "prompt"]


def test_query_pipeline_does_not_restore_summary_dropped_by_comparison_plan(monkeypatch):
    user = User("carol", "Carol Bennett", "manager", ["*"])
    context = RetrievedContext()
    plan = QueryPlan(
        query="Compare recent closed-won and closed-lost deals",
        route="hybrid",
        sql_hint="closed_outcome_comparison",
        account_ids=["*"],
    )
    monkeypatch.setattr(query_pipeline, "ensure_store_ready", lambda: True)
    monkeypatch.setattr(query_pipeline, "load_user", lambda _user_id: user)
    monkeypatch.setattr(
        query_pipeline,
        "run_input_guardrails",
        lambda query, _user: GuardrailResult(passed=True, sanitized_text=query),
    )
    monkeypatch.setattr(query_pipeline, "build_query_plan", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(query_pipeline, "retrieve", lambda _plan: context)
    monkeypatch.setattr(query_pipeline, "synthesize", lambda retrieved: retrieved)

    def fail_if_called(*_args):
        raise AssertionError("Unrelated summary must be skipped.")

    monkeypatch.setattr(
        query_pipeline,
        "filter_summary_for_query",
        fail_if_called,
    )

    def build_prompt(_query, prompt_context):
        assert not prompt_context.conversation_summary
        return [{"role": "user", "content": "prompt"}]

    monkeypatch.setattr(query_pipeline, "build_prompt", build_prompt)
    monkeypatch.setattr(query_pipeline, "format_sources", lambda _context: [])
    monkeypatch.setattr(
        query_pipeline,
        "generate_structured_answer",
        lambda _messages: StructuredAnswer(answer="comparison", status="answered"),
    )
    monkeypatch.setattr(
        query_pipeline,
        "run_output_guardrails",
        lambda answer, *_args, **_kwargs: (answer, []),
    )

    result = query_pipeline.answer_query(
        "Compare recent closed-won and closed-lost deals",
        "carol",
        conversation_summary="Prior Prospecting result for Northstar Freight",
    )

    assert result.answer == "comparison"


def test_follow_up_prompt_includes_summary_and_plan_resolves_its_entity(monkeypatch):
    summary = "The active opportunity is Figma's Enterprise Q4 opportunity."
    assert intent_router.query_references_conversation("What happened next?")
    assert not intent_router.query_references_conversation(
        "Top 5 deals by amount in Prospecting"
    )
    context = synthesize(RetrievedContext(conversation_summary=summary))
    messages = build_prompt("What happened next?", context)
    assert summary in messages[1]["content"]

    monkeypatch.setattr(
        intent_router.knowledge_graph,
        "find_entities_in_text",
        lambda text: ["ACC-001"] if "Figma" in text else [],
    )
    monkeypatch.setattr(
        intent_router,
        "describe_entity",
        lambda _entity_id: ("ACC-001", "account", "Figma Inc.", {"ACC-001"}),
    )
    monkeypatch.setattr(
        intent_router.knowledge_graph,
        "get_related_ids",
        lambda _account_id, _entity_type: ["OPP-001"],
    )
    monkeypatch.setattr(intent_router, "classify_intent", lambda _query, _entities: "structured")

    plan = intent_router.build_query_plan(
        "What happened next?",
        User("alice", "Alice", "rep", ["ACC-001"]),
        conversation_summary=summary,
    )

    assert plan.query == "What happened next?"
    assert plan.entity_ids == ["ACC-001"]
    assert plan.opportunity_ids == ["OPP-001"]
    assert plan.conversation_summary == summary


def test_chat_keeps_user_fixed_and_resets_memory_after_exit(monkeypatch):
    users = {
        "alice": User("alice", "Alice Rao", "rep", ["ACC-001"]),
        "bob": User("bob", "Bob Lee", "rep", ["ACC-003"]),
    }
    inputs = iter([
        "1",
        "first question",
        ":user bob",
        "What happened next?",
        ":exit",
        "2",
        "third question",
        ":quit",
    ])
    calls = []

    monkeypatch.setattr("main.query_pipeline.ensure_store_ready", lambda: True)
    monkeypatch.setattr("main.input_guardrails.list_users", lambda: ["alice", "bob"])
    monkeypatch.setattr("main.input_guardrails.load_user", lambda user_id: users[user_id])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    monkeypatch.setattr("main.print_answer", lambda *_args, **_kwargs: None)

    def fake_answer_query(question, user_id, **kwargs):
        calls.append((question, user_id, kwargs["conversation_summary"]))
        return AnswerResult(answer=f"answer to {question}")

    monkeypatch.setattr("main.query_pipeline.answer_query", fake_answer_query)
    monkeypatch.setattr(
        "main.summarize_recent_conversation",
        lambda turns: f"memory-{len(turns)}",
    )

    assert cmd_chat(SimpleNamespace(user=None, debug=False)) == 0
    assert calls == [
        ("first question", "alice", ""),
        ("What happened next?", "alice", "memory-1"),
        ("third question", "bob", ""),
    ]
