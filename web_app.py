"""Run the local multi-user Flask chat application with `python web_app.py`."""
from __future__ import annotations

import settings
from src.web.app import create_app
from src.web.auto_refresh import RawDataAutoRefresher

app = create_app()


if __name__ == "__main__":
    auto_refresher = RawDataAutoRefresher().start(wait_for_initial=True)
    try:
        app.run(
            host=settings.SERVER_HOST,
            port=settings.SERVER_PORT,
            debug=False,
            threaded=True,
        )
    finally:
        auto_refresher.stop()
