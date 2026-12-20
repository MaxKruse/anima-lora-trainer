"""Open a folder in the platform file manager, or an allowed release page."""

import os
import subprocess
import sys
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

_ALLOWED_RELEASES_PATH = "/MaxKruse/anima-lora-trainer/releases"
# Module-level so tests can inject a fake browser opener.
browser_open = webbrowser.open


def open_path(path: Path) -> None:
    if os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(
            ["open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    else:
        subprocess.Popen(
            ["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


def is_allowed_url(url: str) -> bool:
    """Only Anima Studio release pages on github.com may be opened."""
    if not isinstance(url, str) or not url:
        return False
    if any(ch in url for ch in " \t\r\n\0"):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme != "https" or parts.netloc != "github.com":
        return False
    if parts.username is not None or parts.password is not None:
        return False
    path = parts.path
    if ".." in path or "%2e" in path.lower() or "\\" in path:
        return False
    return path == _ALLOWED_RELEASES_PATH or path.startswith(_ALLOWED_RELEASES_PATH + "/")


def open_url(url: str) -> None:
    """Open an allowlisted release page in the default browser."""
    if not is_allowed_url(url):
        raise ValueError("only Anima Studio release pages may be opened")
    if not browser_open(url):
        raise OSError("the release page could not be opened in a browser")
