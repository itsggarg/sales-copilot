import sqlite3

import pytest

import settings
from src.llm import client as llm_client
from src.query import retrieval_orchestrator
from src.storage import sql_store
from schemas import QueryPlan


@pytest.fixture
def text_sql_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SQLITE_PATH", tmp_path / "sales.db")
    sql_store.init_db()

    conn = sqlite3.connect(settings.SQLITE_PATH)
    try:
        conn.executemany(
            "INSERT INTO accounts (account_id, name) VALUES (?, ?)",
            [("ACC-1", "Alpha"), ("ACC-2", "Beta")],
        )
        conn.executemany(
            "INSERT INTO opportunities (opportunity_id, account_id, name, amount, stage) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                ("OPPORTUNITY-1", "ACC-1", "Alpha renewal", 100.0, "Closed Won"),
                ("OPPORTUNITY-2", "ACC-2", "Beta renewal", 900.0, "Closed Won"),
            ],
        )
        conn.executemany(
            "INSERT INTO opportunity_history (history_id, opportunity_id, field, new_value) "
            "VALUES (?, ?, ?, ?)",
            [("H-1", "OPPORTUNITY-1", "stage", "Closed Won"),
             ("H-2", "OPPORTUNITY-2", "stage", "Closed Won")],
        )
        conn.executemany(
            "INSERT INTO meetings (meeting_id, title, account_id) VALUES (?, ?, ?)",
            [("M-1", "Alpha meeting", "ACC-1"), ("M-2", "Beta meeting", "ACC-2")],
        )
        conn.executemany(
            "INSERT INTO meeting_attendees (meeting_id, email, name) VALUES (?, ?, ?)",
            [("M-1", "alpha@example.com", "Alpha"), ("M-2", "beta@example.com", "Beta")],
        )
        conn.commit()
    finally:
        conn.close()


def test_text_to_sql_scopes_generated_query_to_allowed_accounts(text_sql_db, monkeypatch):
    monkeypatch.setattr(
        llm_client,
        "chat_json",
        lambda *args, **kwargs: {
            "sql": "SELECT account_id, name FROM opportunities ORDER BY name",
            "params": [],
        },
    )

    rows = sql_store.text_to_sql("List opportunities", ["ACC-1"])

    assert rows == [{"account_id": "ACC-1", "name": "Alpha renewal"}]


def test_text_to_sql_scopes_history_and_attendees(text_sql_db):
    rows = sql_store._run_scoped_text_sql(
        "SELECT history_id AS value FROM opportunity_history "
        "UNION ALL SELECT email AS value FROM meeting_attendees ORDER BY value",
        (),
        {"ACC-1"},
    )

    assert rows == [
        {"value": "H-1"},
        {"value": "alpha@example.com"},
    ]


def test_text_to_sql_rejects_schema_qualified_base_table_access(text_sql_db):
    with pytest.raises(sqlite3.DatabaseError):
        sql_store._run_scoped_text_sql(
            "SELECT name FROM main.opportunities",
            (),
            {"ACC-1"},
        )


def test_text_to_sql_uses_bound_parameters(text_sql_db, monkeypatch):
    monkeypatch.setattr(
        llm_client,
        "chat_json",
        lambda *args, **kwargs: {
            "sql": "SELECT name FROM opportunities WHERE name = ?",
            "params": ["Alpha renewal"],
        },
    )

    rows = sql_store.text_to_sql("Find Alpha renewal", ["ACC-1"])

    assert rows == [{"name": "Alpha renewal"}]


def test_text_to_sql_returns_no_rows_without_account_scope(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("The LLM must not be called for an empty account scope.")

    monkeypatch.setattr(llm_client, "chat_json", fail_if_called)

    assert sql_store.text_to_sql("List opportunities", []) == []


@pytest.mark.parametrize("route", ["structured", "hybrid"])
def test_retrieval_uses_text_to_sql_results(text_sql_db, monkeypatch, route):
    monkeypatch.setattr(retrieval_orchestrator, "_ENABLE_TEXT_TO_SQL", True)
    monkeypatch.setattr(sql_store, "get_opportunities_by_filter", lambda **kwargs: [])
    monkeypatch.setattr(
        sql_store,
        "text_to_sql",
        lambda question, account_ids: [{"total_amount": 100.0}],
    )
    plan = QueryPlan(
        query="What is the total amount?",
        route=route,
        account_ids=["ACC-1"],
    )

    rows = retrieval_orchestrator.retrieve_structured(plan)

    assert rows == [{"row_type": "query_result", "total_amount": 100.0}]


@pytest.mark.parametrize(
    "hint",
    [
        "opportunity_outcome",
        "opportunity_timeline",
        "opportunity_amount",
        "opportunity_stage",
        "open_pipeline",
        "opportunities_for_account",
    ],
)
def test_unimplemented_hints_still_use_text_to_sql(text_sql_db, monkeypatch, hint):
    monkeypatch.setattr(retrieval_orchestrator, "_ENABLE_TEXT_TO_SQL", True)
    monkeypatch.setattr(sql_store, "get_opportunities_by_filter", lambda **kwargs: [])
    calls = []

    def fake_text_to_sql(question, account_ids):
        calls.append((question, account_ids))
        return [{"count": 7}]

    monkeypatch.setattr(sql_store, "text_to_sql", fake_text_to_sql)
    plan = QueryPlan(
        query="How many opportunities are in Negotiation with amount over 100000?",
        route="structured",
        account_ids=["ACC-1"],
        sql_hint=hint,
    )

    rows = retrieval_orchestrator.retrieve_structured(plan)

    assert rows == [{"row_type": "query_result", "count": 7}]
    assert calls == [(plan.query, ["ACC-1"])]
