"""UTF-8 stdio hardening for the backend process.

The desktop app spawns the backend without a console, so piped stdio falls
back to the locale codepage (cp1252 on this machine) and the checkmark and
warning glyphs the CLI layer prints raise UnicodeEncodeError - that was the
validate endpoint's 500. Force UTF-8 on this process's streams, and on the
stdio of every Python child spawned afterwards (train/prep jobs).
"""

import os
import sys


def force_utf8_stdio() -> None:
    """Make stdio UTF-8 for this process and for Python children."""
    # Job children inherit the environment. PYTHONIOENCODING fixes their
    # stdio encoding without switching the whole interpreter to UTF-8 mode
    # (which would also change file-I/O default encodings).
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
