"""Static serving for the built web frontend.

The installed shell runs WebView2 against the backend's static mount. The
HTML shell must never be served from cache: its hashed asset names change on
every build, and a cached old index.html keeps the WebView on the previous
UI after an in-place installer upgrade. The shell also navigates with a
per-launch cache-busting query (app/desktop/src-tauri/src/runtime.rs), but
the HTTP cache policy here is the server-side guarantee for direct browser
use as well.
"""

from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


class StudioStaticFiles(StaticFiles):
    """StaticFiles that marks HTML responses as no-store."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        content_type = response.headers.get("content-type", "")
        if content_type.startswith("text/html"):
            response.headers["Cache-Control"] = "no-store"
        return response
