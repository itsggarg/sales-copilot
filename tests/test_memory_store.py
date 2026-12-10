from schemas import ExtractedInsight
from src.storage import sql_store


def _insight(source_file, record_id, value, account_id="ACC-001"):
    return ExtractedInsight(
        source_type="email",
        source_file=source_file,
        source_record_id=record_id,
        insight_type="fact",
        subject="Enterprise Q4",
        predicate="budget concern",
        value=value,
        evidence=f"The budget is {value}.",
        account_id=account_id,
        opportunity_id="OPP-001",
    )


def test_memory_versions_retractions_and_resolution_are_account_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(sql_store.settings, "SQLITE_PATH", tmp_path / "memory.sqlite3")
    file_a = "emails/a.jsonl"
    file_b = "emails/b.jsonl"
    first = _insight(file_a, "EM-001", "too high")
    competing = _insight(file_b, "EM-002", "within budget")

    assert sql_store.replace_memory_entries({file_a}, [first], {file_a: "hash-a"}) == 1
    assert sql_store.replace_memory_entries({file_b}, [competing], {file_b: "hash-b"}) == 1

    conflicts = sql_store.get_memory_conflicts(["ACC-001"])
    assert len(conflicts) == 1
    assert {row["value"] for row in conflicts[0]["candidates"]} == {
        "too high",
        "within budget",
    }
    assert sql_store.get_memory_conflicts(["ACC-OTHER"]) == []
    retrieved_conflict = sql_store.get_memory_insights(
        "budget concern", ["ACC-001"], limit=1
    )
    assert len(retrieved_conflict) == 2
    assert {row["conflict_status"] for row in retrieved_conflict} == {
        "unresolved conflict"
    }

    selected = next(
        row for row in conflicts[0]["candidates"] if row["value"] == "within budget"
    )
    sql_store.resolve_memory_conflict(
        conflicts[0]["memory_key"],
        selected["entry_id"],
        ["ACC-001"],
        "alice",
        "Confirmed against account notes",
    )
    assert sql_store.get_memory_conflicts(["ACC-001"]) == []
    retrieved = sql_store.get_memory_insights("budget concern", ["ACC-001"])
    assert len(retrieved) == 1
    assert retrieved[0]["value"] == "within budget"
    assert retrieved[0]["conflict_status"] == "resolved"

    replacement = _insight(file_a, "EM-001", "revised budget")
    assert sql_store.replace_memory_entries(
        {file_a}, [replacement], {file_a: "hash-a2"}
    ) == 1
    history = sql_store.get_memory_history(conflicts[0]["memory_key"], ["ACC-001"])
    assert {row["version"] for row in history if row["source_file"] == file_a} == {1, 2}
    assert any(row["status"] == "superseded" for row in history)
    assert sql_store.get_memory_conflicts(["ACC-001"])

    sql_store.delete_by_source_file(file_a, memory_status="retracted")
    history = sql_store.get_memory_history(conflicts[0]["memory_key"], ["ACC-001"])
    assert any(row["status"] == "retracted" for row in history)


def test_memory_replacement_is_idempotent_and_full_wipe_preserves_history(tmp_path, monkeypatch):
    monkeypatch.setattr(sql_store.settings, "SQLITE_PATH", tmp_path / "memory.sqlite3")
    source_file = "emails/a.jsonl"
    insight = _insight(source_file, "EM-001", "too high")
    hashes = {source_file: "same-hash"}

    assert sql_store.replace_memory_entries({source_file}, [insight], hashes) == 1
    assert sql_store.replace_memory_entries({source_file}, [insight], hashes) == 0

    key = sql_store.relationship_memory_key("OPP-001", "belongs_to", "ACC-001")
    sql_store.wipe_all(preserve_memory=True)
    assert sql_store.get_memory_history(
        sql_store._memory_key(insight), ["ACC-001"]
    )
    assert key != sql_store._memory_key(insight)


def test_empty_source_files_are_tracked_for_one_time_memory_backfill(tmp_path, monkeypatch):
    monkeypatch.setattr(sql_store.settings, "SQLITE_PATH", tmp_path / "memory.sqlite3")
    file_hashes = {"crm/accounts.csv": "empty-claims-hash"}

    assert sql_store.get_stale_memory_sources(file_hashes) == {"crm/accounts.csv"}
    assert sql_store.replace_memory_entries(
        {"crm/accounts.csv"}, [], file_hashes
    ) == 0
    assert sql_store.get_stale_memory_sources(file_hashes) == set()

    sql_store.delete_by_source_file("crm/accounts.csv")
    assert sql_store.get_stale_memory_sources(file_hashes) == {"crm/accounts.csv"}
