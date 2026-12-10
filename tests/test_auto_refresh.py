import threading
import time

from src.web.auto_refresh import RawDataAutoRefresher


def test_auto_refreshes_added_modified_and_deleted_ingestion_files(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    condition = threading.Condition()
    refresh_calls = []

    def refresh():
        with condition:
            refresh_calls.append(time.monotonic())
            condition.notify_all()

    def wait_for_calls(count):
        with condition:
            assert condition.wait_for(lambda: len(refresh_calls) >= count, timeout=2)

    watcher = RawDataAutoRefresher(
        raw_dir=raw_dir,
        refresh_fn=refresh,
        poll_interval=0.01,
        debounce_seconds=0.05,
        retry_delay_seconds=0.1,
    )
    watcher.start(wait_for_initial=True)
    try:
        wait_for_calls(1)
        opportunities_file = raw_dir / "crm" / "opportunities.csv"
        opportunities_file.parent.mkdir()
        opportunities_file.write_text("version 1", encoding="utf-8")
        time.sleep(0.02)
        opportunities_file.write_text("version 2", encoding="utf-8")
        wait_for_calls(2)
        time.sleep(0.1)
        assert len(refresh_calls) == 2

        opportunities_file.write_text("version 3", encoding="utf-8")
        wait_for_calls(3)

        opportunities_file.unlink()
        wait_for_calls(4)

        (raw_dir / "users.json").write_text("{}", encoding="utf-8")
        time.sleep(0.1)
        assert len(refresh_calls) == 4
    finally:
        watcher.stop()


def test_auto_refresh_waits_for_raw_directory_to_appear(tmp_path):
    raw_dir = tmp_path / "raw"
    refresh_called = threading.Event()
    watcher = RawDataAutoRefresher(
        raw_dir=raw_dir,
        refresh_fn=refresh_called.set,
        poll_interval=0.01,
        debounce_seconds=0.02,
        retry_delay_seconds=0.1,
    )
    watcher.start(wait_for_initial=True)
    try:
        assert not refresh_called.is_set()
        raw_dir.mkdir()
        (raw_dir / "opportunities.csv").write_text("opportunity", encoding="utf-8")
        assert refresh_called.wait(timeout=2)
    finally:
        watcher.stop()
