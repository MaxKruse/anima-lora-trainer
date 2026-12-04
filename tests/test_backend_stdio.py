"""Backend stdio hardening.

The desktop app spawns the backend without a console, so piped stdio falls
back to the locale codepage (cp1252 here) and the checkmark/warning glyphs
the CLI layer prints raise UnicodeEncodeError - that is the validate
endpoint's 500. The backend must force UTF-8 stdio regardless of the
launcher's environment, and pass it on to job children.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_child(code: str) -> subprocess.CompletedProcess:
    """Run code with the UTF-8 env vars stripped and stdout piped."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONUTF8", "PYTHONIOENCODING")
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=ROOT,
        timeout=60,
        check=False,
    )


def test_piped_child_prints_checkmark_after_force():
    result = _run_child(
        "from app.backend.stdio import force_utf8_stdio\n"
        "force_utf8_stdio()\n"
        "print('\\u2713 ok')\n"
    )
    assert result.returncode == 0, result.stderr
    assert "\u2713 ok" in result.stdout


def test_job_children_inherit_utf8_stdio():
    result = _run_child(
        "from app.backend.stdio import force_utf8_stdio\n"
        "force_utf8_stdio()\n"
        "import subprocess, sys\n"
        "child = subprocess.run(\n"
        "    [sys.executable, '-c', 'print(chr(0x2713))'], capture_output=True\n"
        ")\n"
        "print('rc', child.returncode)\n"
    )
    assert result.returncode == 0, result.stderr
    assert "rc 0" in result.stdout
