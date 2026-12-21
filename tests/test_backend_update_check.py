"""Manual update notice: update_check module, routes and release URL guard.

The GitHub API is injected at module level (`update_check.http_get_json`)
and the browser opener at module level (`platform_open.browser_open`), so
every test runs without network or a real browser. ADR 0005: the check is
read-only, manual, and failure-tolerant.
"""

import urllib.error
import webbrowser
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.backend import about, platform_open, update_check

RELEASE_TAG_URL = (
    "https://github.com/MaxKruse/anima-lora-trainer/releases/tag/v1.1.0"
)
RELEASES_PAGE = "https://github.com/MaxKruse/anima-lora-trainer/releases"
RULE34_ACCOUNT_OPTIONS = "https://rule34.xxx/index.php?page=account&s=options"


def release(tag="v1.1.0", **overrides):
    data = {
        "tag_name": tag,
        "html_url": RELEASE_TAG_URL,
        "published_at": "2026-12-19T10:00:00Z",
        "body": "## Changes\n- thing",
    }
    data.update(overrides)
    return data


@pytest.fixture(autouse=True)
def clean_update_cache():
    update_check.reset_cache()
    yield
    update_check.reset_cache()


@pytest.fixture
def current_version(monkeypatch):
    def set_version(version):
        monkeypatch.setattr(about, "about", lambda: {"app_version": version})

    return set_version


@pytest.fixture
def github(monkeypatch):
    state = SimpleNamespace(calls=[], release=None, error=None)

    def fake_http(url, timeout):
        state.calls.append({"url": url, "timeout": timeout})
        if state.error is not None:
            raise state.error
        return state.release

    monkeypatch.setattr(update_check, "http_get_json", fake_http)
    return state


@pytest.fixture
def client():
    from app.backend import main

    return TestClient(main.app)


# ── Version comparison ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "current,latest,expected",
    [
        ("1.2.3", "1.2.4", True),
        ("v1.2.3", "v1.2.4", True),
        ("1.2.3", "v1.2.3", False),
        ("1.2.3+build.7", "1.2.3", False),
        ("1.2.3", "1.2.3+other", False),
        ("1.2.3-alpha", "1.2.3", True),
        ("1.2.3", "1.2.3-alpha", False),
        ("1.2.3-alpha.1", "1.2.3-alpha.2", True),
        ("2.0.0", "1.99.99", False),
    ],
)
def test_semver_comparison(current, latest, expected):
    assert update_check.is_newer(latest, current) is expected


def test_http_get_json_identifies_itself_and_uses_a_short_timeout(monkeypatch):
    seen = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"tag_name": "v1.0.0"}'

    def fake_urlopen(request, timeout=None):
        seen["request"] = request
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(update_check.urllib.request, "urlopen", fake_urlopen)
    payload = update_check.http_get_json("https://api.github.com/x", 4.0)
    assert payload == {"tag_name": "v1.0.0"}
    assert seen["timeout"] == 4.0
    assert seen["request"].get_header("User-agent") == "Anima-Studio"
    assert 0 < update_check.http_get_json_timeout <= 10


# ── Check results ────────────────────────────────────────────────────────


def test_update_available_reports_release_details(current_version, github):
    current_version("1.0.0")
    github.release = release("v1.1.0")
    result = update_check.check_update()
    assert result == {
        "current_version": "1.0.0",
        "latest_version": "v1.1.0",
        "update_available": True,
        "url": RELEASE_TAG_URL,
        "published_at": "2026-12-19T10:00:00Z",
        "notes": "## Changes\n- thing",
        "checked_at": result["checked_at"],
        "error": None,
    }
    assert isinstance(result["checked_at"], float)
    assert github.calls[0]["url"] == update_check.LATEST_RELEASE_API
    assert 0 < github.calls[0]["timeout"] <= 10


def test_up_to_date_reports_no_update(current_version, github):
    current_version("1.2.0")
    github.release = release("v1.2.0")
    result = update_check.check_update()
    assert result["update_available"] is False
    assert result["error"] is None
    assert result["latest_version"] == "v1.2.0"


def test_prerelease_current_is_older_than_release(current_version, github):
    current_version("1.0.0-rc.1")
    github.release = release("v1.0.0")
    assert update_check.check_update()["update_available"] is True


def test_prerelease_latest_is_older_than_release(current_version, github):
    current_version("1.0.0")
    github.release = release("v1.0.0-rc.1")
    assert update_check.check_update()["update_available"] is False


def test_network_failure_degrades_to_an_error(current_version, github):
    current_version("1.0.0")
    github.error = urllib.error.URLError("dns failure")
    result = update_check.check_update()
    assert result["update_available"] is False
    assert result["latest_version"] is None
    assert result["url"] == RELEASES_PAGE
    assert "network" in result["error"].lower()
    assert "dns failure" in result["error"]


def test_http_404_is_classified_with_the_repo(current_version, github):
    current_version("1.0.0")
    github.error = urllib.error.HTTPError(
        update_check.LATEST_RELEASE_API, 404, "Not Found", {}, None
    )
    error = update_check.check_update()["error"]
    assert "GitHub API" in error
    assert "404" in error
    assert "MaxKruse/anima-lora-trainer" in error


def test_http_rate_limit_is_classified(current_version, github):
    current_version("1.0.0")
    github.error = urllib.error.HTTPError(
        update_check.LATEST_RELEASE_API, 403, "Forbidden", {}, None
    )
    error = update_check.check_update()["error"]
    assert "rate limit" in error.lower()
    assert "403" in error


def test_unparsable_json_degrades_to_an_error(current_version, github):
    current_version("1.0.0")
    github.error = ValueError("Expecting value")
    error = update_check.check_update()["error"]
    assert error.startswith("GitHub API returned an unexpected response")


def test_malformed_payload_is_an_error_not_a_crash(current_version, github):
    current_version("1.0.0")
    github.release = ["not", "a", "release"]
    result = update_check.check_update()
    assert result["update_available"] is False
    assert result["latest_version"] is None
    assert "unexpected" in result["error"].lower()


def test_missing_tag_is_an_error(current_version, github):
    current_version("1.0.0")
    payload = release()
    del payload["tag_name"]
    github.release = payload
    result = update_check.check_update()
    assert result["update_available"] is False
    assert result["latest_version"] is None
    assert "tag" in result["error"].lower()


def test_unparsable_latest_tag_is_reported(current_version, github):
    current_version("1.0.0")
    github.release = release("nightly")
    result = update_check.check_update()
    assert result["update_available"] is False
    assert result["latest_version"] == "nightly"
    assert "nightly" in result["error"]


@pytest.mark.parametrize("version", ["dev", "unknown", "1.0"])
def test_unparsable_current_version_never_offers_an_update(
    version, current_version, github
):
    current_version(version)
    github.release = release("v2.0.0")
    result = update_check.check_update()
    assert result["update_available"] is False
    assert result["latest_version"] == "v2.0.0"
    assert result["url"] == RELEASE_TAG_URL
    assert version in result["error"]


def test_missing_html_url_falls_back_to_the_releases_page(current_version, github):
    current_version("1.0.0")
    payload = release("v1.1.0")
    del payload["html_url"]
    github.release = payload
    result = update_check.check_update()
    assert result["update_available"] is True
    assert result["url"] == RELEASES_PAGE


def test_notes_are_truncated_and_optional(current_version, github):
    current_version("1.0.0")
    github.release = release("v1.1.0", body="x" * 5000)
    assert len(update_check.check_update()["notes"]) == 4000
    update_check.reset_cache()
    github.release = release("v1.1.0", body=None)
    assert update_check.check_update()["notes"] is None


# ── Caching ──────────────────────────────────────────────────────────────


def test_result_is_cached_until_reset(current_version, github):
    current_version("1.0.0")
    github.release = release("v2.0.0")
    first = update_check.check_update()
    second = update_check.check_update()
    assert len(github.calls) == 1
    assert second == first
    update_check.reset_cache()
    update_check.check_update()
    assert len(github.calls) == 2


def test_failures_are_cached_too(current_version, github):
    current_version("1.0.0")
    github.error = urllib.error.URLError("offline")
    update_check.check_update()
    update_check.check_update()
    assert len(github.calls) == 1


def test_cache_expires_after_ttl(current_version, github, monkeypatch):
    current_version("1.0.0")
    github.release = release("v1.1.0")
    update_check.check_update()
    monkeypatch.setattr(update_check, "UPDATE_CACHE_TTL", 0.0)
    update_check.check_update()
    assert len(github.calls) == 2


# ── Routes ───────────────────────────────────────────────────────────────


def test_update_check_route_returns_json_shape(client, current_version, github):
    current_version("1.0.0")
    github.release = release("v1.1.0")
    r = client.get("/api/update-check")
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {
        "current_version",
        "latest_version",
        "update_available",
        "url",
        "published_at",
        "notes",
        "checked_at",
        "error",
    }
    assert body["current_version"] == "1.0.0"
    assert body["latest_version"] == "v1.1.0"
    assert body["update_available"] is True
    assert body["url"] == RELEASE_TAG_URL


def test_update_check_route_degrades_offline(client, current_version, github):
    current_version("1.0.0")
    github.error = urllib.error.URLError("offline")
    r = client.get("/api/update-check")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["update_available"] is False
    assert "network" in body["error"].lower()


# ── Release URL guard and opener ─────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        RELEASES_PAGE,
        "https://github.com/MaxKruse/anima-lora-trainer/releases/latest",
        RELEASE_TAG_URL,
        RULE34_ACCOUNT_OPTIONS,
    ],
)
def test_allowed_release_urls(url):
    assert platform_open.is_allowed_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/MaxKruse/anima-lora-trainer/releases",
        "https://github.com/Other/repo/releases",
        "https://github.com/MaxKruse/anima-lora-trainer",
        "https://github.com/MaxKruse/anima-lora-trainer/releases/../../evil",
        "https://github.com/MaxKruse/anima-lora-trainer/releases/%2e%2e/%2e%2e/evil",
        "https://evil.example/MaxKruse/anima-lora-trainer/releases",
        "https://github.com/MaxKruse/anima-lora-trainer/releases-evil",
        "https://user@github.com/MaxKruse/anima-lora-trainer/releases",
        "http://rule34.xxx/index.php?page=account&s=options",
        "https://rule34.xxx/index.php?page=account&s=login",
        "https://rule34.xxx/index.php?page=post&s=list",
        "https://rule34.xxx/index.php?page=account&s=options&extra=1",
        "https://user@rule34.xxx/index.php?page=account&s=options",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "//github.com/MaxKruse/anima-lora-trainer/releases",
        "",
    ],
)
def test_disallowed_urls_are_rejected(url):
    assert platform_open.is_allowed_url(url) is False


def test_browser_open_is_webbrowser_open():
    assert platform_open.browser_open is webbrowser.open


def test_open_url_uses_the_injected_opener(monkeypatch):
    opened = []
    monkeypatch.setattr(
        platform_open, "browser_open", lambda url: opened.append(url) or True
    )
    platform_open.open_url(RELEASE_TAG_URL)
    assert opened == [RELEASE_TAG_URL]


def test_open_url_rejects_without_opening(monkeypatch):
    monkeypatch.setattr(
        platform_open,
        "browser_open",
        lambda url: pytest.fail("the browser must not be opened"),
    )
    with pytest.raises(ValueError):
        platform_open.open_url("https://github.com/Other/repo/releases")


def test_open_url_route_opens_an_allowed_release(client, monkeypatch):
    opened = []
    monkeypatch.setattr(
        platform_open, "browser_open", lambda url: opened.append(url) or True
    )
    r = client.post("/api/open-url", json={"url": RELEASE_TAG_URL})
    assert r.status_code == 200, r.text
    assert r.json() == {"opened": RELEASE_TAG_URL}
    assert opened == [RELEASE_TAG_URL]


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/MaxKruse/anima-lora-trainer/releases",
        "https://github.com/Other/repo/releases",
        "https://github.com/MaxKruse/anima-lora-trainer/releases/../../evil",
        "file:///etc/passwd",
    ],
)
def test_open_url_route_rejects_disallowed(client, monkeypatch, url):
    monkeypatch.setattr(
        platform_open,
        "browser_open",
        lambda target: pytest.fail("the browser must not be opened"),
    )
    r = client.post("/api/open-url", json={"url": url})
    assert r.status_code == 400, r.text
    assert r.json()["detail"]


def test_open_url_route_is_strict(client):
    assert client.post("/api/open-url", json={}).status_code == 422
    assert client.post("/api/open-url", json={"url": "x", "extra": 1}).status_code == 422
    assert client.post("/api/open-url", json={"url": 5}).status_code == 422
