"""FastAPI application entry point for the Roamly backend.

Local use only: start it with `uv run roamly-web` (127.0.0.1:8000, one worker).
"""

import sys
from collections.abc import Sequence

from fastapi import FastAPI

from roamly.web.api import add_web_api
from roamly.web.runs import WebRuns

HOST = "127.0.0.1"
PORT = 8000


def create_app(runs: WebRuns | None = None, *, allowed_hosts: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="Roamly API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        """Report that the service is running."""
        return {"status": "ok"}

    add_web_api(app, runs, allowed_hosts=allowed_hosts)
    return app


app = create_app()


def serve(argv: Sequence[str] | None = None) -> int:
    """`roamly-web`: serve the API on 127.0.0.1 with a single worker."""
    import uvicorn

    del argv
    uvicorn.run("roamly.main:app", host=HOST, port=PORT, workers=1)
    return 0


if __name__ == "__main__":
    sys.exit(serve())
