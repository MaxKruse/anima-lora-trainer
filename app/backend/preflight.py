"""First-run and setup preflight checks.

Surfaced by the first-run setup checklist and the Settings page; the
training gate blocks only on the conditions that would actually make
training fail (models, environment, disk). Every check reports
ok / warning / blocking with one clear next action; the OS-dependent
probes are module-level indirections so the checks run hermetically in
tests and never raise (a broken probe degrades to a warning, not a 500).
"""

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from app.backend import capabilities, config, settings
from scripts.constants import MODEL_PATHS

OK = "ok"
WARNING = "warning"
BLOCKING = "blocking"

# Environment + models need headroom; below the warn threshold the app
# still runs, below the block threshold it cannot reliably do anything.
DISK_WARN_BYTES = 15 * 1024**3
DISK_BLOCK_BYTES = 5 * 1024**3

_disk_usage = shutil.disk_usage

_WEBVIEW2_CLIENT_KEY = r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"


@dataclass(frozen=True)
class Check:
    id: str
    label: str
    status: str
    detail: str
    action: str | None = None
    action_label: str | None = None

    def view(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "status": self.status,
            "detail": self.detail,
            "action": self.action,
            "action_label": self.action_label,
        }


# ── OS probes (patched in tests) ─────────────────────────────────────────


def _run_nvidia_smi() -> tuple[int, str] | None:
    """(returncode, stdout) of an nvidia-smi query; None when the probe
    cannot run at all (no binary, spawn failure, timeout)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.returncode, result.stdout


def _read_webview2_version() -> str | None:
    """Installed WebView2 runtime version from the registry, or None."""
    if sys.platform != "win32":
        return None
    import winreg

    for flag in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, _WEBVIEW2_CLIENT_KEY, 0, winreg.KEY_READ | flag
            ) as key:
                version, _ = winreg.QueryValueEx(key, "pv")
                if isinstance(version, str) and version:
                    return version
        except OSError:
            continue
    return None


def _find_uv_in(dirs: list[Path]) -> Path | None:
    names = ("uv.exe", "uv") if os.name == "nt" else ("uv",)
    for directory in dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _find_uv() -> Path | None:
    """uv executable: PATH first, then the standard install locations -
    the same order the desktop shell uses."""
    found = _find_uv_in(
        [Path(d) for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    )
    if found is not None:
        return found
    home = Path.home()
    return _find_uv_in([home / ".local" / "bin", home / ".cargo" / "bin"])


def _venv_dir() -> Path:
    """The Python environment the backend runs from: UV_PROJECT_ENVIRONMENT
    (the shell's bundled venv, inherited by the backend child), else the
    repo's own .venv."""
    env = os.environ.get("UV_PROJECT_ENVIRONMENT")
    if env:
        return Path(env)
    return config.PROJECT_ROOT / ".venv"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ── Checks ───────────────────────────────────────────────────────────────


def gpu_check() -> Check:
    result = _run_nvidia_smi()
    if result is not None and result[0] == 0 and result[1].strip():
        first = result[1].strip().splitlines()[0]
        name, _, driver = first.partition(",")
        return Check(
            "gpu",
            "NVIDIA GPU",
            OK,
            f"{name.strip()} (driver {driver.strip()})",
        )
    return Check(
        "gpu",
        "NVIDIA GPU",
        WARNING,
        "No NVIDIA GPU or driver detected - training needs one.",
    )


def _existing_ancestor(path: Path) -> Path:
    """The nearest existing ancestor - disk_usage needs a real path, and
    the datasets folder may not exist yet on a fresh install."""
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return path


def disk_check() -> Check:
    try:
        usage = _disk_usage(_existing_ancestor(config.DATASETS_DIR))
    except OSError:
        return Check(
            "disk",
            "Disk space",
            WARNING,
            "Could not determine free disk space on the data drive.",
        )
    free_gb = usage.free / 1024**3
    total_gb = usage.total / 1024**3
    detail = f"{free_gb:.1f} GB free of {total_gb:.1f} GB on the data drive."
    if usage.free < DISK_BLOCK_BYTES:
        return Check("disk", "Disk space", BLOCKING, f"Critically low - {detail} Free space before the environment and base models can be set up.")
    if usage.free < DISK_WARN_BYTES:
        return Check("disk", "Disk space", WARNING, f"Low for the full setup (environment + base models need ~15 GB) - {detail}")
    return Check("disk", "Disk space", OK, detail)


def uv_check() -> Check:
    found = _find_uv()
    if found is not None:
        return Check("uv", "uv package manager", OK, str(found))
    return Check(
        "uv",
        "uv package manager",
        BLOCKING,
        "uv not found - the app cannot build or update its Python environment.",
        action="install-uv",
        action_label="How to install uv",
    )


def webview2_check() -> Check:
    if sys.platform != "win32":
        return Check("webview2", "WebView2 runtime", OK, "Not checked on this platform.")
    version = _read_webview2_version()
    if version is not None:
        return Check("webview2", "WebView2 runtime", OK, f"Version {version}.")
    return Check(
        "webview2",
        "WebView2 runtime",
        WARNING,
        "WebView2 runtime not found - the app window may fail to start. "
        "Installing Microsoft Edge also installs it.",
        action="install-webview2",
        action_label="WebView2 download",
    )


def env_check() -> Check:
    venv = _venv_dir()
    python = next(
        (
            candidate
            for candidate in (venv / "Scripts" / "python.exe", venv / "bin" / "python")
            if candidate.exists()
        ),
        None,
    )
    if python is None:
        return Check(
            "env",
            "Python environment",
            BLOCKING,
            f"No usable environment at {venv}. The app rebuilds it on the next start.",
        )
    stamp = venv / ".anima-sync-stamp"
    lock = config.PROJECT_ROOT / "uv.lock"
    if stamp.is_file() and lock.is_file():
        recorded = stamp.read_text(encoding="utf-8").strip()
        if recorded != _sha256_file(lock):
            return Check(
                "env",
                "Python environment",
                WARNING,
                "The environment predates the current uv.lock - it resyncs on the next start.",
            )
        return Check("env", "Python environment", OK, f"Ready at {venv} (matches uv.lock).")
    return Check("env", "Python environment", OK, f"Ready at {venv}.")


def models_check() -> Check:
    root = config.models_dir()
    missing: list[str] = []
    for rel in MODEL_PATHS.values():
        path = root / Path(rel).relative_to("models")
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(path.name)
    if not missing:
        return Check("models", "Base models", OK, f"All three files in {root}.")
    return Check(
        "models",
        "Base models",
        BLOCKING,
        "Missing or incomplete: " + ", ".join(missing) + f" (expected in {root}).",
        action="download-models",
        action_label="Download base models",
    )


def datasets_check() -> Check:
    target = config.DATASETS_DIR
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".anima-write-probe"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return Check(
            "datasets",
            "Datasets folder",
            BLOCKING,
            f"Cannot write to {target}: {exc}",
        )
    return Check("datasets", "Datasets folder", OK, str(target))


def rule34_check() -> Check:
    if not capabilities.sidecar_available("download"):
        return Check(
            "rule34",
            "Rule34 API key",
            OK,
            "Download component is not included in this build; no API key is needed.",
        )
    download = settings.effective()["download"]
    api_key = (download.get("rule34_api_key") or "").strip()
    user_id = (download.get("rule34_user_id") or "").strip()
    if api_key and user_id:
        return Check(
            "rule34",
            "Rule34 API key",
            OK,
            "Your rule34.xxx API key and user ID are configured.",
        )
    return Check(
        "rule34",
        "Rule34 API key",
        WARNING,
        "Dataset downloads need your own rule34.xxx API key and user ID. "
        "Get them at rule34.xxx Account > Options > API Access Credentials "
        "(https://rule34.xxx/index.php?page=account&s=options), then add them "
        "in Settings > Download defaults.",
        action="rule34-credentials",
        action_label="How to get an API key",
    )


_CHECKS = (
    gpu_check,
    disk_check,
    uv_check,
    webview2_check,
    env_check,
    models_check,
    datasets_check,
    rule34_check,
)

# The training gate: blocking conditions among these would make a training
# run fail immediately or corrupt state. GPU/driver problems stay warnings
# (the user may know better), and WebView2 only affects the shell.
TRAIN_GATE_IDS = ("disk", "env", "models")
GATE_CHECKS = (disk_check, env_check, models_check)


def run_checks() -> list[Check]:
    return [check() for check in _CHECKS]


def train_gate_blockers() -> list[Check]:
    """Blocking conditions for starting a training run, without the
    non-gate probes (POST /api/train and the Train page both use this)."""
    return [
        result
        for result in (probe() for probe in GATE_CHECKS)
        if result.status == BLOCKING
    ]


def view(checks: list[Check] | None = None) -> dict:
    checks = checks if checks is not None else run_checks()
    blockers = [
        c for c in checks if c.id in TRAIN_GATE_IDS and c.status == BLOCKING
    ]
    return {
        "checks": [c.view() for c in checks],
        "ready": not any(c.status == BLOCKING for c in checks),
        "train_ready": not blockers,
        "train_blockers": [
            {"id": c.id, "label": c.label, "detail": c.detail, "action": c.action}
            for c in blockers
        ],
    }
