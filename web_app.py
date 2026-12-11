"""Run the local multi-user Flask chat application with `python web_app.py`."""
from __future__ import annotations

import threading

import settings
from config import assert_config_valid
from src.web.app import create_app
from src.web.auto_refresh import RawDataAutoRefresher
from src.llm.client import warm_embedder

# Fail fast on misconfiguration before the Flask app is created.
try:
    assert_config_valid()
except RuntimeError as exc:
    print(f"Configuration error: {exc}", flush=True)
    raise

app = create_app()


if __name__ == "__main__":
    # Serve immediately; queries report store_not_ready until the background
    # initial refresh completes instead of blocking startup on provider calls.
    auto_refresher = RawDataAutoRefresher().start(wait_for_initial=False)
    threading.Thread(target=warm_embedder, name="embedder-warmup", daemon=True).start()
    try:
        app.run(
            host=settings.SERVER_HOST,
            port=settings.SERVER_PORT,
            debug=False,
            threaded=True,
        )
    finally:
        auto_refresher.stop()
