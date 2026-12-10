import sqlite3

import settings
from src.storage import sql_store


def test_full_store_wipe_discards_unmanaged_tables_and_rebuilds_indexes(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "sales.db"
    monkeypatch.setattr(settings, "SQLITE_PATH", database_path)
    sql_store.init_db()

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TABLE stale_metadata (metadata_key TEXT PRIMARY KEY, value TEXT)"
        )
        connection.execute("INSERT INTO stale_metadata VALUES ('old', 'unused')")
        connection.execute(
            """INSERT INTO opportunities
               (opportunity_id, account_id, name, amount, stage)
               VALUES ('OPP-001', 'ACC-001', 'Example', 1000, 'Proposal')"""
        )

    sql_store.wipe_all()

    assert sql_store.run_query("SELECT COUNT(*) AS count FROM opportunities") == [
        {"count": 0}
    ]
    assert not sql_store.run_query(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'stale_metadata'"
    )
    assert sql_store.run_query(
        "SELECT name FROM sqlite_master WHERE type = 'index' "
        "AND name = 'idx_opportunities_account_id'"
    ) == [{"name": "idx_opportunities_account_id"}]
