import pytest

import settings
from src.pipelines import refresh_pipeline
from schemas import ChangeSet, RawRecord
from src.ingestion.insight_extractor import InsightExtractionError


def test_full_rebuild_does_not_wipe_store_when_raw_directory_is_missing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path / "missing-raw")
    wipe_calls = []
    monkeypatch.setattr(refresh_pipeline, "_wipe_everything", lambda: wipe_calls.append(True))

    with pytest.raises(FileNotFoundError, match="Raw data directory"):
        refresh_pipeline.full_rebuild()

    assert wipe_calls == []


def test_incremental_refresh_rejects_missing_raw_directory_before_change_detection(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path / "missing-raw")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Change detection must not treat a missing directory as deletions.")

    monkeypatch.setattr(refresh_pipeline.change_detector, "detect_changes", fail_if_called)

    with pytest.raises(FileNotFoundError, match="Raw data directory"):
        refresh_pipeline.incremental_refresh()


def test_full_rebuild_does_not_wipe_store_when_loading_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path)
    wipe_calls = []
    monkeypatch.setattr(refresh_pipeline, "_wipe_everything", lambda: wipe_calls.append(True))
    monkeypatch.setattr(
        refresh_pipeline, "_build_world",
        lambda *_args: (_ for _ in ()).throw(ValueError("malformed meeting JSON")),
    )

    with pytest.raises(ValueError, match="malformed meeting JSON"):
        refresh_pipeline.full_rebuild()

    assert wipe_calls == []


def test_incremental_refresh_does_not_delete_before_loading_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path)
    monkeypatch.setattr(
        refresh_pipeline.change_detector, "detect_changes",
        lambda _path: ChangeSet(modified=["meetings/bad.json"]),
    )
    monkeypatch.setattr(refresh_pipeline.change_detector, "load_manifest", lambda: {"files": {}})
    monkeypatch.setattr(refresh_pipeline, "_hash_current_files", lambda _path: {})
    monkeypatch.setattr(
        refresh_pipeline, "_build_world",
        lambda *_args: (_ for _ in ()).throw(ValueError("malformed meeting JSON")),
    )
    delete_calls = []
    monkeypatch.setattr(
        refresh_pipeline, "_delete_files_with_status",
        lambda *args, **kwargs: delete_calls.append((args, kwargs)),
    )

    with pytest.raises(ValueError, match="malformed meeting JSON"):
        refresh_pipeline.incremental_refresh()

    assert delete_calls == []


def test_incremental_refresh_backfills_memory_without_rewriting_source_stores(
    tmp_path, monkeypatch
):
    (tmp_path / "crm").mkdir()
    (tmp_path / "crm" / "accounts.csv").write_text("account_id\nACC-001\n")
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path)
    monkeypatch.setattr(refresh_pipeline.change_detector, "detect_changes", lambda _path: ChangeSet())
    monkeypatch.setattr(
        refresh_pipeline.change_detector,
        "load_manifest",
        lambda: {"files": {}, "last_refresh": "2026-03-01T00:00:00+00:00"},
    )
    hashes = {"crm/accounts.csv": "hash"}
    monkeypatch.setattr(refresh_pipeline, "_hash_current_files", lambda _path: hashes)
    monkeypatch.setattr(
        refresh_pipeline.sql_store,
        "get_stale_memory_sources",
        lambda _hashes: {"crm/accounts.csv"},
    )
    world = refresh_pipeline._World([], [], [], {}, {}, hashes)
    monkeypatch.setattr(refresh_pipeline, "_build_world", lambda *_args: world)
    monkeypatch.setattr(refresh_pipeline.sql_store, "init_db", lambda: None)
    monkeypatch.setattr(refresh_pipeline.vector_store, "init_collection", lambda: None)
    monkeypatch.setattr(refresh_pipeline, "_delete_files_with_status", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(refresh_pipeline, "_stale_link_files", lambda *_args, **_kwargs: set())
    monkeypatch.setattr(
        refresh_pipeline,
        "_stale_relationship_files",
        lambda *_args, **_kwargs: set(),
    )
    writes = []
    monkeypatch.setattr(
        refresh_pipeline,
        "_write_files",
        lambda _world, files, _timings, memory_only=False: (
            writes.append((files, memory_only)) or 0
        ),
    )
    monkeypatch.setattr(refresh_pipeline, "_write_graph", lambda *_args: None)
    monkeypatch.setattr(
        refresh_pipeline,
        "_save_manifest",
        lambda *_args, **_kwargs: None,
    )

    summary = refresh_pipeline.incremental_refresh()

    assert writes == [({"crm/accounts.csv"}, True)]
    assert summary.n_chunks == 0


def test_incremental_refresh_retries_memory_backfill_with_raw_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path)
    monkeypatch.setattr(
        refresh_pipeline.change_detector, "detect_changes",
        lambda _path: ChangeSet(new=["emails/new.jsonl"]),
    )
    monkeypatch.setattr(refresh_pipeline.change_detector, "load_manifest", lambda: {"files": {}})
    hashes = {"emails/new.jsonl": "new", "emails/failed.jsonl": "old"}
    monkeypatch.setattr(refresh_pipeline, "_hash_current_files", lambda _path: hashes)
    monkeypatch.setattr(
        refresh_pipeline.sql_store, "get_stale_memory_sources",
        lambda _hashes: {"emails/failed.jsonl"},
    )
    world = refresh_pipeline._World([], [], [], {}, {}, hashes)
    monkeypatch.setattr(refresh_pipeline, "_build_world", lambda *_args: world)
    monkeypatch.setattr(refresh_pipeline.sql_store, "init_db", lambda: None)
    monkeypatch.setattr(refresh_pipeline.vector_store, "init_collection", lambda: None)
    monkeypatch.setattr(refresh_pipeline, "_delete_files_with_status", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(refresh_pipeline, "_stale_link_files", lambda *_args, **_kwargs: set())
    monkeypatch.setattr(refresh_pipeline, "_stale_relationship_files", lambda *_args, **_kwargs: set())
    writes = []

    def write(_world, files, _timings, memory_only=False, warnings=None):
        writes.append((files, memory_only))
        return 0

    monkeypatch.setattr(refresh_pipeline, "_write_files", write)
    monkeypatch.setattr(refresh_pipeline, "_write_graph", lambda *_args: None)
    monkeypatch.setattr(refresh_pipeline, "_save_manifest", lambda *_args, **_kwargs: None)

    refresh_pipeline.incremental_refresh()

    assert writes == [
        ({"emails/new.jsonl"}, False),
        ({"emails/failed.jsonl"}, True),
    ]


def test_chunking_uses_documented_batch_and_entity_link_helpers():
    record = RawRecord(
        source_type="email", source_file="emails/a.jsonl", record_id="EM-1",
        content="The customer approved the pilot.",
        metadata={"subject": "Pilot", "sent_at": "2026-03-01T00:00:00Z"},
    )

    chunks = refresh_pipeline._chunks_for(
        [record], {"EM-1": {"account_id": "ACC-001", "opportunity_id": "OPP-001"}}
    )

    assert chunks
    assert all(chunk.account_id == "ACC-001" for chunk in chunks)
    assert all(chunk.opportunity_id == "OPP-001" for chunk in chunks)
    assert all(chunk.metadata["account_id"] == "ACC-001" for chunk in chunks)


def test_full_wipe_uses_graph_helper_and_clears_memory(tmp_path, monkeypatch):
    from schemas import Entity

    graph_path = tmp_path / "graph.json"
    monkeypatch.setattr(settings, "GRAPH_PATH", graph_path)
    monkeypatch.setattr(settings, "MANIFEST_PATH", tmp_path / "manifest.json")
    refresh_pipeline.knowledge_graph.build_graph([Entity("ACC-1", "account", "Account")], [])
    refresh_pipeline.knowledge_graph.save_graph()
    monkeypatch.setattr(refresh_pipeline.sql_store, "wipe_all", lambda **_kwargs: None)
    monkeypatch.setattr(refresh_pipeline.vector_store, "wipe_all", lambda: None)

    refresh_pipeline._wipe_everything()

    assert not graph_path.exists()
    assert refresh_pipeline.knowledge_graph._graph().number_of_nodes() == 0


def test_insight_model_failure_does_not_abort_core_file_ingestion(monkeypatch):
    source_file = "crm/opportunities.csv"
    record = RawRecord(
        source_type="crm_opportunity",
        source_file=source_file,
        record_id="OPP-001",
        content="",
        metadata={"opportunity_id": "OPP-001"},
    )
    world = refresh_pipeline._World(
        records=[record],
        entities=[],
        relations=[],
        index={},
        links={},
        hashes={source_file: "hash"},
    )
    written = []
    warnings = []

    def fail_extraction(*_args, **_kwargs):
        raise InsightExtractionError("empty JSON response")

    monkeypatch.setattr(refresh_pipeline, "_memory_entries_for_files", fail_extraction)
    monkeypatch.setattr(
        refresh_pipeline.sql_store,
        "replace_memory_entries",
        lambda *_args, **_kwargs: pytest.fail("Failed sources must remain unprocessed."),
    )
    monkeypatch.setattr(
        refresh_pipeline.sql_store,
        "upsert_records",
        lambda records, links=None: written.extend(records),
    )
    monkeypatch.setattr(refresh_pipeline.sql_store, "record_source_file", lambda *_args: None)

    chunks = refresh_pipeline._write_files(
        world, {source_file}, {}, warnings=warnings
    )

    assert chunks == 0
    assert written == [record]
    assert len(warnings) == 1
    assert "core data will still be refreshed" in warnings[0]
    assert refresh_pipeline._make_summary(warnings=warnings).warnings == warnings
