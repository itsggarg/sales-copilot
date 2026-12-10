"""Watch raw ingestion files and refresh the local stores when they change."""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Callable

import settings
from src.ingestion import change_detector
from src.pipelines import refresh_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RawDataAutoRefresher:
    def __init__(
        self,
        raw_dir: Path | None = None,
        refresh_fn: Callable[[], object] | None = None,
        poll_interval: float = 1.0,
        debounce_seconds: float = 1.5,
        retry_delay_seconds: float = 5.0,
    ):
        if poll_interval <= 0 or debounce_seconds < 0 or retry_delay_seconds <= 0:
            raise ValueError("Auto-refresh intervals must be positive (debounce may be zero).")
        self.raw_dir = Path(raw_dir or settings.RAW_DIR)
        self.refresh_fn = refresh_fn or refresh_pipeline.refresh
        self.poll_interval = poll_interval
        self.debounce_seconds = debounce_seconds
        self.retry_delay_seconds = retry_delay_seconds
        self._stop_event = threading.Event()
        self._initial_check_done = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, wait_for_initial: bool = False) -> RawDataAutoRefresher:
        if self._thread is not None and self._thread.is_alive():
            if wait_for_initial:
                self._initial_check_done.wait()
            return self

        self._stop_event.clear()
        self._initial_check_done.clear()
        self._thread = threading.Thread(
            target=self._watch,
            name="raw-data-auto-refresh",
            daemon=True,
        )
        self._thread.start()
        if wait_for_initial:
            self._initial_check_done.wait()
        return self

    def stop(self, timeout: float | None = 10.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("Raw-data auto-refresh is still completing during shutdown.")

    def _snapshot(self) -> tuple[tuple[str, int, int], ...] | None:
        if not self.raw_dir.is_dir():
            return None

        snapshot = []
        for relative_path in change_detector.list_raw_files(self.raw_dir):
            try:
                stat = (self.raw_dir / relative_path).stat()
            except FileNotFoundError:
                continue
            snapshot.append((relative_path, stat.st_size, stat.st_mtime_ns))
        return tuple(snapshot)

    def _refresh(self) -> bool:
        try:
            self.refresh_fn()
        except Exception:
            logger.exception("Automatic refresh failed; it will be retried.")
            return False
        logger.info("Automatic raw-data refresh completed.")
        return True

    def _watch(self) -> None:
        observed: tuple[tuple[str, int, int], ...] | None = None
        pending_since: float | None = None
        retry_at = 0.0
        try:
            try:
                observed = self._snapshot()
            except OSError:
                logger.exception("Could not inspect raw data during auto-refresh startup.")

            if observed is None:
                logger.warning("Auto-refresh is waiting for raw data directory: %s", self.raw_dir)
            elif self._refresh():
                try:
                    after_refresh = self._snapshot()
                except OSError:
                    logger.exception("Could not verify raw data after startup refresh.")
                    pending_since = time.monotonic()
                    retry_at = pending_since + self.retry_delay_seconds
                else:
                    if after_refresh != observed:
                        pending_since = time.monotonic()
                        observed = after_refresh
            else:
                pending_since = time.monotonic()
                retry_at = pending_since + self.retry_delay_seconds
        finally:
            self._initial_check_done.set()

        while not self._stop_event.wait(self.poll_interval):
            try:
                current = self._snapshot()
            except OSError:
                logger.exception("Could not inspect raw data for auto-refresh.")
                continue

            if current is None:
                if observed is not None:
                    logger.warning("Raw data directory is unavailable: %s", self.raw_dir)
                observed = None
                pending_since = None
                retry_at = 0.0
                continue

            now = time.monotonic()
            if observed is None or current != observed:
                if observed is not None:
                    logger.info("Raw-data changes detected; waiting for files to settle.")
                observed = current
                pending_since = now
                retry_at = 0.0
                continue

            if pending_since is None:
                continue
            if now - pending_since < self.debounce_seconds or now < retry_at:
                continue

            if not self._refresh():
                retry_at = time.monotonic() + self.retry_delay_seconds
                continue

            try:
                after_refresh = self._snapshot()
            except OSError:
                logger.exception("Could not verify raw data after automatic refresh.")
                retry_at = time.monotonic() + self.retry_delay_seconds
                continue

            if after_refresh != observed:
                observed = after_refresh
                pending_since = time.monotonic() if after_refresh is not None else None
            else:
                pending_since = None
            retry_at = 0.0
