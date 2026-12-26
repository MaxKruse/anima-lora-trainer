"""The web shell must be revalidated instead of replayed from WebView cache."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.backend.web_static import StudioStaticFiles


def _client(tmp_path: Path) -> TestClient:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>App</body></html>", encoding="utf-8")
    assets = dist / "assets"
    assets.mkdir()
    (assets / "app-abc123.js").write_text("console.log('app')", encoding="utf-8")
    app = FastAPI()
    app.mount("/", StudioStaticFiles(directory=dist, html=True), name="static")
    return TestClient(app)


def test_html_shell_is_served_no_store(tmp_path: Path):
    client = _client(tmp_path)

    for path in ("/", "/index.html"):
        response = client.get(path)
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"


def test_hashed_assets_keep_their_default_cache_headers(tmp_path: Path):
    response = _client(tmp_path).get("/assets/app-abc123.js")

    assert response.status_code == 200, response.text
    assert "cache-control" not in response.headers
