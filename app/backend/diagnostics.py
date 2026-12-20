"""Support diagnostics bundle (0.13).

POST /api/diagnostics/export (or ``python -m app.backend.diagnostics``
when the backend itself will not start) writes a zip under the data
dir: system facts, the config with secret-looking keys redacted, the
recent backend logs, and the newest job records with their log tails.

Never in the bundle: datasets, images, captions or model weights -
only metadata and log text. Every source is tolerated missing (a dev
run has no backend logs); each included log is tail-capped.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

from app.backend import about, config, preflight, settings
from app.backend.job_runtime import read_json

MAX_BUNDLE_LOGS = 10        # backend-*.log files included
MAX_BUNDLE_RECORDS = 20     # job records included
LOG_TAIL_BYTES = 1024 * 1024  # per included log file

_SECRET_KEY = re.compile(
    r"(token|secret|password|passwd|api_?key|credential|authorization)",
    re.IGNORECASE,
)
_TRUNCATION_MARKER = b"[... earlier output truncated ...]\n"


def redact(obj):
    """Replace values under secret-looking keys (the config currently
    holds none; the hook stays for future secrets)."""
    if isinstance(obj, dict):
        return {
            k: "[redacted]" if _SECRET_KEY.search(str(k)) else redact(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


def _gpu_facts() -> dict | None:
    result = preflight._run_nvidia_smi()
    if result is None or result[0] != 0:
        return None
    lines = result[1].strip().splitlines()
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    return {"name": parts[0] if parts else None,
            "driver_version": parts[1] if len(parts) > 1 else None}


def _memory_facts() -> dict | None:
    """Total/available RAM via the Windows API; None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return {
                "total_bytes": stat.ullTotalPhys,
                "available_bytes": stat.ullAvailPhys,
            }
    except Exception:
        return None
    return None


def _facts() -> dict:
    facts = about.about()
    base = settings.config_base() or config.PROJECT_ROOT
    disk = shutil.disk_usage(base)
    return {
        "created_at": time.time(),
        "app_version": facts["app_version"],
        "engine_commit": facts["engine_commit"],
        "python": facts["python"],
        "torch": facts["torch"],
        "uv_lock": facts["uv_lock"],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "gpu": _gpu_facts(),
        "memory": _memory_facts(),
        "data_dir": str(base),
        "disk": {"total_bytes": disk.total, "free_bytes": disk.free},
    }


def _tail_bytes(path: Path, cap: int | None = None) -> bytes | None:
    """The last `cap` bytes of a file at a line boundary, or the whole
    file when smaller; None when unreadable."""
    cap = LOG_TAIL_BYTES if cap is None else cap
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > cap:
                f.seek(-cap, 2)
                data = f.read()
                newline = data.find(b"\n")
                if newline != -1:
                    data = data[newline + 1 :]
                return _TRUNCATION_MARKER + data
            return f.read()
    except OSError:
        return None


def _job_records() -> list[dict]:
    """The newest job records (by started_at), unreadable ones skipped."""
    records = []
    jobs_dir = config.JOBS_DIR
    if not jobs_dir.is_dir():
        return []
    for path in jobs_dir.glob("*.json"):
        data = read_json(path)
        if isinstance(data, dict) and isinstance(data.get("id"), str):
            records.append(data)
    records.sort(
        key=lambda r: r.get("started_at") if isinstance(r.get("started_at"), (int, float)) else 0.0,
        reverse=True,
    )
    return records[:MAX_BUNDLE_RECORDS]


def build_bundle(dest_dir: Path | None = None) -> Path:
    """Write the diagnostics zip; returns its path."""
    base = settings.config_base() or config.PROJECT_ROOT
    dest_dir = Path(dest_dir) if dest_dir is not None else base / "diagnostics"
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = dest_dir / f"diagnostics-{stamp}.zip"
    tmp = dest.with_suffix(".tmp")

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("facts.json", json.dumps(_facts(), indent=2))
        config_path = settings.config_path()
        if config_path is not None and config_path.is_file():
            raw = read_json(config_path)
            if raw is not None:
                zf.writestr("config.json", json.dumps(redact(raw), indent=2))
        logs_dir = base / "logs"
        if logs_dir.is_dir():
            for log in sorted(logs_dir.glob("backend-*.log"))[-MAX_BUNDLE_LOGS:]:
                data = _tail_bytes(log)
                if data is not None:
                    zf.writestr(f"logs/{log.name}", data)
            env_log = logs_dir / "env-setup.log"
            if env_log.is_file():
                data = _tail_bytes(env_log)
                if data is not None:
                    zf.writestr("logs/env-setup.log", data)
        for record in _job_records():
            zf.writestr(
                f"jobs/{record['id']}.json", json.dumps(record, indent=2)
            )
            log_tail = _tail_bytes(config.JOBS_DIR / "logs" / f"{record['id']}.log")
            if log_tail is not None:
                zf.writestr(f"jobs/logs/{record['id']}.log", log_tail)

    os.replace(tmp, dest)
    return dest


def main() -> int:
    """CLI entry: build a bundle without the backend (the shell's error
    page and support scripts use it when the server will not start)."""
    path = build_bundle()
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())