"""Manual update notice for Anima Studio (docs/adr/0005).

Checks the latest public GitHub release and compares its tag with the app
version the desktop shell injects. Read-only and failure-tolerant: transport,
HTTP and payload problems become `error` strings in a normal response, never
an exception. Results (including failures) are cached for 10 minutes so the
About panel does not hammer the unauthenticated GitHub API.
"""

import json
import re
import time
import urllib.error
import urllib.request

from app.backend import about

GITHUB_REPO = "MaxKruse/anima-lora-trainer"
LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{GITHUB_REPO}/releases"
UPDATE_CACHE_TTL = 600.0
NOTES_LIMIT = 4000
http_get_json_timeout = 5.0

_SEMVER_RE = re.compile(
    r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


def http_get_json(url: str, timeout: float):
    request = urllib.request.Request(url, headers={"User-Agent": "Anima-Studio"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def parse_semver(value: str) -> tuple[int, int, int, str | None] | None:
    """(major, minor, patch, prerelease) for an optional-v semver tag."""
    if not isinstance(value, str):
        return None
    match = _SEMVER_RE.match(value.strip())
    if match is None:
        return None
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        match.group("pre"),
    )


def _prerelease_key(pre: str | None) -> tuple:
    # A release sorts after any prerelease; prerelease identifiers compare
    # numerically when numeric and lexically otherwise (semver 11).
    if pre is None:
        return (1,)
    parts = []
    for ident in pre.split("."):
        if ident.isdigit():
            parts.append((0, int(ident), ""))
        else:
            parts.append((1, 0, ident))
    return (0, tuple(parts))


def version_key(value: str) -> tuple | None:
    parsed = parse_semver(value)
    if parsed is None:
        return None
    major, minor, patch, pre = parsed
    return (major, minor, patch) + _prerelease_key(pre)


def is_newer(latest: str, current: str) -> bool:
    """True when `latest` is a later semver than `current`. Unparsable
    versions never produce an update offer."""
    latest_key = version_key(latest)
    current_key = version_key(current)
    if latest_key is None or current_key is None:
        return False
    return latest_key > current_key


def classify_error(exc: BaseException) -> str:
    """User-facing copy for update check failures (network, GitHub API)."""
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 404:
            return (
                f"GitHub API returned 404 for {GITHUB_REPO} - the repository or "
                "its releases may have moved"
            )
        if exc.code in (403, 429):
            return (
                f"GitHub API rate limit or access denied (HTTP {exc.code}) - "
                "try again later"
            )
        return f"GitHub API error (HTTP {exc.code}) - try again later"
    if isinstance(exc, urllib.error.URLError):
        return (
            f"network error ({exc.reason}) - check your internet connection "
            "and proxy settings"
        )
    if isinstance(exc, TimeoutError):
        return (
            "network error (timed out) - check your internet connection "
            "and try again"
        )
    if isinstance(exc, ValueError):
        return f"GitHub API returned an unexpected response ({exc})"
    return str(exc) or exc.__class__.__name__


_cache: dict | None = None


def reset_cache() -> None:
    global _cache
    _cache = None


def check_update() -> dict:
    global _cache
    cached = _cache
    if (
        cached is not None
        and time.time() - cached["at"] < UPDATE_CACHE_TTL
    ):
        return dict(cached["result"])
    result = _build_result()
    _cache = {"at": time.time(), "result": result}
    return dict(result)


def _base_result(current: str) -> dict:
    return {
        "current_version": current,
        "latest_version": None,
        "update_available": False,
        "url": RELEASES_PAGE,
        "published_at": None,
        "notes": None,
        "checked_at": time.time(),
        "error": None,
    }


def _apply_release(result: dict, release: object) -> None:
    if not isinstance(release, dict):
        result["error"] = (
            f"GitHub API returned an unexpected response for {GITHUB_REPO}: "
            "expected a release object"
        )
        return
    tag = release.get("tag_name")
    if not isinstance(tag, str) or not tag.strip():
        result["error"] = "GitHub API response has no release tag"
        return
    tag = tag.strip()
    result["latest_version"] = tag
    html_url = release.get("html_url")
    if isinstance(html_url, str) and html_url:
        result["url"] = html_url
    published = release.get("published_at")
    if isinstance(published, str):
        result["published_at"] = published
    body = release.get("body")
    if isinstance(body, str) and body:
        result["notes"] = body[:NOTES_LIMIT]
    latest_key = version_key(tag)
    if latest_key is None:
        result["error"] = (
            f"latest release tag {tag!r} is not a semver version - "
            "update check skipped"
        )
        return
    current_key = version_key(result["current_version"])
    if current_key is None:
        result["error"] = (
            f"current app version {result['current_version']!r} is not a semver "
            "version - update check skipped"
        )
        return
    result["update_available"] = latest_key > current_key


def _build_result() -> dict:
    result = _base_result(about.about()["app_version"])
    try:
        release = http_get_json(LATEST_RELEASE_API, http_get_json_timeout)
    except Exception as exc:  # any transport/HTTP/parse failure degrades
        result["error"] = classify_error(exc)
        return result
    _apply_release(result, release)
    return result
