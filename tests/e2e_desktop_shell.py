"""Desktop-shell E2E: supervisor lifecycle against the built exe.

Run:  uv run python tests/e2e_desktop_shell.py
(preferably after: cargo build --release in app/desktop/src-tauri)

The app pops up a window for ~30s - that is expected, it is cleaned up.
Never touches processes it did not start: aborts if an Anima Studio
instance or anything else already holds port 10200.

Checks, in order:
  1. the backend a fresh app spawns becomes healthy on :10200
  1b. GET /api/health identifies the service as anima-studio and reports the
      runtime root and data dir the shell handed over (0.15)
  2. the supervisor writes a backend log (start/healthy markers + the
     backend's own output) under %LOCALAPPDATA%/Anima Studio/logs
  3. killing the backend tree makes the supervisor log the exit and
     respawn the backend (port comes back, second log file appears)
  4. killing the app takes its whole tree down and frees the port
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXE = REPO / "app" / "desktop" / "src-tauri" / "target" / "release" / "anima-studio.exe"
PORT = 10200
LOG_DIR = Path(os.environ.get("LOCALAPPDATA", ".")) / "Anima Studio" / "logs"

_failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        _failures.append(name)
    return ok


def port_open(timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=timeout):
            return True
    except OSError:
        return False


def get_json(path: str) -> dict:
    url = f"http://127.0.0.1:{PORT}{path}"
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_port(want_open: bool, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_open() == want_open:
            return True
        time.sleep(0.5)
    return False


def ps(script: str) -> str:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, check=False,
    )
    return r.stdout.strip()


def child_processes(parent_pid: int) -> list[tuple[int, str]]:
    out = ps(
        f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={parent_pid}' "
        "| ForEach-Object { \"$($_.ProcessId)|$($_.Name)\" }"
    )
    result = []
    for line in out.splitlines():
        if "|" in line:
            pid, _, name = line.partition("|")
            try:
                result.append((int(pid), name))
            except ValueError:
                pass
    return result


def process_alive(pid: int) -> bool:
    return ps(
        f"If (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ 'yes' }} else {{ 'no' }}"
    ) == "yes"


def kill_tree(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/F", "/T", "/PID", str(pid)],
        capture_output=True, check=False,
    )


def app_already_running() -> bool:
    r = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq anima-studio.exe", "/FO", "CSV", "/NH"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    return "anima-studio.exe" in r.stdout.lower()


def main() -> int:
    if not EXE.is_file():
        print(f"exe not built: {EXE}\n"
              "  cd app/desktop/src-tauri && cargo build --release")
        return 2
    if app_already_running():
        print("an Anima Studio instance is already running - close it first "
              "(this script never touches processes it did not start)")
        return 2
    if port_open():
        print(f"port {PORT} is already taken - aborting (not killing the owner)")
        return 2

    logs_before = set(LOG_DIR.glob("backend-*.log")) if LOG_DIR.is_dir() else set()

    print(f"launching {EXE.name} ...")
    app = subprocess.Popen([str(EXE)], cwd=str(REPO))
    try:
        if not check("backend becomes healthy on :10200", wait_port(True, 90)):
            return 1

        # -- health identity (0.15) --------------------------------------------
        try:
            health = get_json("/api/health")
        except (OSError, ValueError) as e:
            health = {}
            health_detail = str(e)
        else:
            health_detail = str(health)
        check("health identifies anima-studio",
              health.get("service") == "anima-studio", health_detail)
        project_root = health.get("project_root") or ""
        check("health reports the runtime root",
              bool(project_root) and Path(project_root).resolve() == REPO.resolve(),
              project_root)
        check("health reports a data dir", bool(health.get("data_dir")), health_detail)

        # -- supervisor logging ------------------------------------------------
        time.sleep(1.0)  # let the first lines land
        logs_now = set(LOG_DIR.glob("backend-*.log")) if LOG_DIR.is_dir() else set()
        new_logs = sorted(logs_now - logs_before)
        check("backend log file created", bool(new_logs), str(LOG_DIR))
        if new_logs:
            content = new_logs[0].read_text(encoding="utf-8", errors="replace")
            check("log has lifecycle markers",
                  "backend start" in content and "backend healthy" in content)
            check("backend output is captured",
                  "uvicorn running" in content.lower()
                  or "application startup complete" in content.lower(),
                  "no uvicorn lines in log")

        # -- crash (backend death) -> respawn -----------------------------------
        uvs = [pid for pid, name in child_processes(app.pid) if name.lower() == "uv.exe"]
        if not check("found the backend child (uv.exe)", len(uvs) == 1,
                     str(child_processes(app.pid))):
            return 1
        backend_pids = [uvs[0]] + [pid for pid, _ in child_processes(uvs[0])]
        kill_tree(uvs[0])
        check("backend goes down", wait_port(False, 20))
        check("supervisor respawns the backend", wait_port(True, 40))

        time.sleep(1.0)
        first = new_logs[0].read_text(encoding="utf-8", errors="replace")
        check("log records the child exit + respawn",
              "backend child exited" in first and "respawning in" in first)
        logs_now = set(LOG_DIR.glob("backend-*.log")) if LOG_DIR.is_dir() else set()
        check("respawn wrote its own log file", len(logs_now - logs_before) >= 2)

        # -- app exit -> whole tree down, port free -----------------------------
        kill_tree(app.pid)
        check("app exit frees the port", wait_port(False, 20))
        time.sleep(1.0)
        check("no backend survivors of the app tree",
              all(not process_alive(p) for p in backend_pids),
              str([p for p in backend_pids if process_alive(p)]))
    finally:
        if app.poll() is None:
            kill_tree(app.pid)

    if _failures:
        print(f"\n{len(_failures)} check(s) failed: {', '.join(_failures)}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())