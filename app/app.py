"""ChainSentinel - AML investigator demo.

A single process serves both the JSON API and the React frontend:

* ``/``         - React investigator interface (frontend/dist, built separately)
* ``/api/...``  - FastAPI JSON endpoints
* ``/api/docs`` - OpenAPI documentation

Run with:  ``uvicorn app.app:app --host 0.0.0.0 --port 7860``

The frontend must be built first: ``cd frontend && npm install && npm run build``,
which produces ``frontend/dist/``. In local development it's usually more
convenient to run the FastAPI backend and ``npm run dev`` (Vite) separately -
Vite's dev server proxies ``/api/*`` to this backend (see frontend/vite.config.ts)
and gives you hot reload, which this static mount does not.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import create_app

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

app = create_app()

if FRONTEND_DIST.exists():
    # Serve built JS/CSS/etc. under /assets; index.html is served explicitly
    # below (including as a fallback) since this is a single-page app.
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str) -> FileResponse:
        # Any non-API path that isn't a known static file falls back to
        # index.html, so a future client-side router (or a hard refresh on a
        # deep link) doesn't 404. API routes are registered on `app` before
        # this catch-all, so FastAPI matches them first regardless of order.
        candidate = FRONTEND_DIST / full_path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
