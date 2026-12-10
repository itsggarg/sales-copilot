from schemas import Chunk, QueryPlan, RetrievedContext, User
from src.inference import output_guardrails
from src.query import intent_router, prompt_builder, retrieval_orchestrator
from src.query.synthesizer import synthesize
from src.storage import knowledge_graph, sql_store, vector_store


def test_recommendation_prompt_allows_labeled_general_advice():
    query = "What could have been done to prevent these opportunities from failing?"
    messages = prompt_builder.build_prompt(query, RetrievedContext())

    assert prompt_builder.is_recommendation_request(query)
    assert "general business knowledge" in messages[0]["content"]
    assert "clearly labeled" in messages[0]["content"]
    assert "guaranteed outcomes" in messages[0]["content"]

    ordinary = prompt_builder.build_prompt("What is the opportunity stage?", RetrievedContext())
    assert "Additional instructions because the user explicitly requested recommendations" not in ordinary[0]["content"]


def test_closed_outcome_comparison_retrieves_latest_requested_count_per_stage(monkeypatch):
    query = "What's the difference between the last 5 closed-won vs closed-lost deals — lessons to learn?"
    messages = prompt_builder.build_prompt(query, RetrievedContext())
    calls = []

    def fake_get_opportunities(stage=None, **_kwargs):
        calls.append(stage)
        return [
            {
                "opportunity_id": f"{stage}-{index}",
                "close_date": f"2026-01-{index:02d}",
                "stage": stage,
            }
            for index in range(1, 8)
        ]

    monkeypatch.setattr(sql_store, "get_opportunities_by_filter", fake_get_opportunities)
    monkeypatch.setattr(retrieval_orchestrator, "_ENABLE_TEXT_TO_SQL", False)

    hint = intent_router._sql_hint(query, has_time_range=False)
    plan = QueryPlan(
        query=query,
        route="hybrid",
        account_ids=["*"],
        sql_hint=hint,
    )
    rows = retrieval_orchestrator.retrieve_structured(plan)

    assert hint == "closed_outcome_comparison"
    assert prompt_builder.is_recommendation_request(query)
    assert "answer using the supported records even if explanatory fields are missing" in messages[0]["content"]
    assert calls == ["Closed Won", "Closed Lost"]
    assert len(rows) == 10
    assert {row["stage"] for row in rows} == {"Closed Won", "Closed Lost"}
    assert {
        row["opportunity_id"]
        for row in rows
        if row["stage"] == "Closed Won"
    } == {f"Closed Won-{index}" for index in range(3, 8)}
    assert {
        row["opportunity_id"]
        for row in rows
        if row["stage"] == "Closed Lost"
    } == {f"Closed Lost-{index}" for index in range(3, 8)}


def test_closed_outcome_comparison_forces_hybrid_route(monkeypatch):
    query = "What's the difference between the last 5 closed-won vs closed-lost deals — lessons to learn?"
    prior_summary = "Only Carrier Portal Pilot at Northstar Freight is in Prospecting."
    searched = []
    classifier_calls = []
    monkeypatch.setattr(
        intent_router.knowledge_graph,
        "find_entities_in_text",
        lambda text: searched.append(text) or [],
    )
    monkeypatch.setattr(
        intent_router,
        "classify_intent",
        lambda *_args: classifier_calls.append(_args) or "unstructured",
    )

    plan = intent_router.build_query_plan(
        query,
        User("carol", "Carol Bennett", "manager", ["*"]),
        conversation_summary=prior_summary,
    )

    assert plan.route == "hybrid"
    assert plan.sql_hint == "closed_outcome_comparison"
    assert plan.account_ids == ["*"]
    assert plan.opportunity_ids == []
    assert searched == [query]
    assert classifier_calls == []
    assert plan.conversation_summary == ""


def test_recommendation_retrieval_fetches_scoped_opportunity_evidence_and_graph(monkeypatch):
    rows = [
        {
            "opportunity_id": "OPP-1", "account_id": "ACC-1", "name": "Residency Pilot",
            "stage": "Closed Lost", "loss_reason": "regional data-residency review",
        },
        {
            "opportunity_id": "OPP-2", "account_id": "ACC-2", "name": "Interface Pilot",
            "stage": "Closed Lost", "loss_reason": "integration timing",
        },
        {
            "opportunity_id": "OPP-3", "account_id": "ACC-3", "name": "Out-of-scope Opportunity",
            "stage": "Closed Lost", "loss_reason": "budget",
        },
    ]
    monkeypatch.setattr(retrieval_orchestrator, "_ENABLE_TEXT_TO_SQL", False)
    monkeypatch.setattr(sql_store, "get_opportunities_by_filter", lambda **_kwargs: rows)
    monkeypatch.setattr(sql_store, "get_opportunity_timeline", lambda _opportunity_id: [])

    search_calls = []

    def fake_search(query, top_k, account_ids=None, opportunity_ids=None, time_range=None):
        search_calls.append((account_ids, opportunity_ids))
        if opportunity_ids:
            opportunity_id = opportunity_ids[0]
            return [Chunk(
                chunk_id=f"target-{opportunity_id}",
                text=f"Communication about {opportunity_id}: {query}",
                source_type="email",
                source_file="emails/emails.jsonl",
                source_record_id=f"EM-{opportunity_id}",
                account_id=account_ids[0],
                opportunity_id=opportunity_id,
                score=0.2,
            )]
        return [Chunk(
            chunk_id="global",
            text="General high-scoring communication",
            source_type="email",
            source_file="emails/emails.jsonl",
            source_record_id="EM-GLOBAL",
            score=0.99,
        )]

    monkeypatch.setattr(vector_store, "search", fake_search)

    neighborhoods = []
    account_for_opportunity = {"OPP-1": "ACC-1", "OPP-2": "ACC-2"}

    def fake_neighborhood(entity_id, depth):
        neighborhoods.append(entity_id)
        if entity_id not in account_for_opportunity:
            return {"nodes": [], "edges": []}
        account_id = account_for_opportunity[entity_id]
        return {
            "nodes": [
                {"entity_id": entity_id, "type": "opportunity", "attributes": {"account_id": account_id}},
                {"entity_id": account_id, "type": "account", "attributes": {}},
            ],
            "edges": [],
        }

    monkeypatch.setattr(knowledge_graph, "get_neighborhood", fake_neighborhood)
    monkeypatch.setattr(
        knowledge_graph,
        "describe_subgraph",
        lambda node_ids: [f"Graph fact for {node_id}" for node_id in node_ids],
    )

    plan = QueryPlan(
        query="List all Closed Lost opportunities and suggest prevention actions",
        route="hybrid",
        account_ids=["ACC-1", "ACC-2"],
        sql_hint="closed_lost",
    )
    context = retrieval_orchestrator.retrieve(plan)

    assert (["ACC-1"], ["OPP-1"]) in search_calls
    assert (["ACC-2"], ["OPP-2"]) in search_calls
    assert all(opportunity_id not in {"OPP-3"} for _accounts, opportunity_ids in search_calls for opportunity_id in (opportunity_ids or []))
    assert set(neighborhoods) == {"OPP-1", "OPP-2"}
    assert any("OPP-1" in fact for fact in context.graph_facts)
    assert any("OPP-2" in fact for fact in context.graph_facts)

    diagnostic_chunks = [
        chunk for chunk in context.chunks
        if (chunk.metadata or {}).get("diagnostic_for_opportunities")
    ]
    assert {chunk.opportunity_id for chunk in diagnostic_chunks} == {"OPP-1", "OPP-2"}
    synthesized = synthesize(context)
    assert (synthesized.chunks[0].metadata or {}).get("diagnostic_for_opportunities")


def test_grounding_check_accepts_labeled_general_recommendations(monkeypatch):
    captured_messages = []

    def fake_chat(_role, messages, **_kwargs):
        captured_messages.extend(messages)
        return '{"unsupported_claims": []}'

    monkeypatch.setattr(output_guardrails, "chat", fake_chat)
    result = output_guardrails.check_fact_grounding(
        "General recommendation: validate data residency during qualification.",
        RetrievedContext(),
        allow_general_recommendations=True,
    )

    assert result.passed
    assert "Clearly labeled general recommendations are advice" in captured_messages[0]["content"]
