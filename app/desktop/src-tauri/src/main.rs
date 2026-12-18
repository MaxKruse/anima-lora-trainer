#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{BufRead, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::{
    image::Image,
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconEvent},
    Manager,
};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

const BACKEND_HOST: &str = "127.0.0.1";
const BACKEND_PORT: u16 = 10200;
const BACKEND_URL: &str = "http://127.0.0.1:10200/";
/// Last-resort runtime root for dev machines that keep the repo at the
/// historical location. Installed builds never reach it: the installer
/// bundles the runtime as resources (see tauri.conf.json).
const DEFAULT_REPO: &str = r"C:\Dev\anima-lora-trainer";
/// Consecutive failed starts before the app gives up and shows the error page.
const MAX_FAILED_STARTS: u32 = 3;
/// A start that stays healthy at least this long does not count towards
/// MAX_FAILED_STARTS (an occasional crash after real uptime is worth
/// respawning for, indefinitely).
const HEALTHY_ENOUGH: Duration = Duration::from_secs(30);
/// Cap for the one-time environment sync. A wedged network connection is
/// the only thing this catches; uv's own retries handle the rest.
const SYNC_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// How the runtime root (the Python project the backend + training run
/// from) was located. `Bundled` means the installer shipped the runtime as
/// resources and the shell owns a venv for it; every other source is a dev
/// checkout whose `.venv` plain `uv run` maintains.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RootSource {
    Env,
    Cwd,
    Bundled,
    Default,
}

/// Set only by the tray "Quit" item: the ExitRequested handler must not
/// prevent this one.
static FORCE_QUIT: AtomicBool = AtomicBool::new(false);

/// Set when teardown_child() removes a child we spawned, so the supervisor
/// can tell an intentional shutdown from a crash.
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

/// The environment-sync child (bundled installs only), recorded so an app
/// quit mid-setup cannot orphan it: RunEvent::Exit taskkills it.
static SYNC_CHILD: Mutex<Option<u32>> = Mutex::new(None);

/// Bumped whenever a fresh backend generation replaces the previous one
/// (retry). A supervisor whose generation went stale stops respawning, so
/// two supervisors can never fight over the child slot.
static GENERATION: AtomicU32 = AtomicU32::new(0);

struct Backend {
    child: Mutex<Option<CommandChild>>,
    /// Consecutive starts that did not stay healthy for HEALTHY_ENOUGH.
    failed_starts: AtomicU32,
}

/// True if the backend reports a job still starting/running. Jobs (downloads,
/// training, prep) outlive the window: closing it must not kill their process
/// tree, so while work is in flight the window minimizes instead of closing.
fn has_active_jobs() -> bool {
    let url = format!("http://{BACKEND_HOST}:{BACKEND_PORT}/api/jobs");
    let resp = match reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(1))
        .build()
        .and_then(|client| client.get(&url).send())
    {
        Ok(resp) => resp,
        Err(e) if e.is_timeout() => {
            // The backend is listening but too slow to answer in 1s: it may
            // well be alive with a training job in flight. Treat it as
            // active and refuse the close instead of tree-killing the job.
            return true;
        }
        Err(_) => {
            // Connection refused (or any pre-response transport failure):
            // nothing is listening, the backend is gone - closing is safe.
            return false;
        }
    };
    let Ok(jobs) = resp.json::<Vec<serde_json::Value>>() else {
        // The backend answered but with an unexpected body: it is alive,
        // so assume jobs may be running and block the close.
        return true;
    };
    jobs.iter().any(|j| {
        j.get("status")
            .and_then(|s| s.as_str())
            .is_some_and(|s| s == "starting" || s == "running")
    })
}

/// A usable runtime root: the training entry point plus the uv project
/// files the environment bootstrap syncs from.
fn is_runtime_root(path: &Path) -> bool {
    path.join("scripts/train.py").is_file()
        && path.join("pyproject.toml").is_file()
        && path.join("uv.lock").is_file()
}

/// Resolution order: ANIMA_ROOT (dev override, taken as-is), the current
/// dir, the bundled resources, the machine default. Pure core so every
/// branch is testable without an AppHandle.
fn pick_root(
    env_root: Option<String>,
    cwd: &Path,
    candidates: &[PathBuf],
    default: &Path,
) -> Option<(PathBuf, RootSource)> {
    if let Some(root) = env_root {
        return Some((PathBuf::from(root), RootSource::Env));
    }
    if is_runtime_root(cwd) {
        return Some((cwd.to_path_buf(), RootSource::Cwd));
    }
    for cand in candidates {
        if is_runtime_root(cand) {
            return Some((cand.clone(), RootSource::Bundled));
        }
    }
    if is_runtime_root(default) {
        return Some((default.to_path_buf(), RootSource::Default));
    }
    None
}

/// Where Tauri may have put the bundled resources (the layout varies
/// between platform and installer), plus the exe's own directory.
fn resource_candidates(app: &tauri::AppHandle) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(dir) = app.path().resource_dir() {
        out.push(dir.join("resources"));
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                out.push(exe_dir.join("resources"));
                out.push(exe_dir.to_path_buf());
            }
        }
        out.push(dir);
    }
    out
}

fn runtime_root(app: &tauri::AppHandle) -> Option<(PathBuf, RootSource)> {
    pick_root(
        std::env::var("ANIMA_ROOT").ok(),
        &std::env::current_dir().unwrap_or_default(),
        &resource_candidates(app),
        Path::new(DEFAULT_REPO),
    )
}

/// The uv executable: PATH first, then the standard install locations - a
/// uv installed moments ago is not on this process's PATH yet, but the
/// error page's Retry should still find it without an app restart.
fn find_uv() -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
    if let Some(found) = find_uv_in(&dirs) {
        return Some(found);
    }
    std::env::var("USERPROFILE")
        .ok()
        .map(PathBuf::from)
        .and_then(|home| {
            find_uv_in(&[home.join(".local").join("bin"), home.join(".cargo").join("bin")])
        })
}

fn find_uv_in(dirs: &[PathBuf]) -> Option<PathBuf> {
    dirs.iter()
        .map(|dir| dir.join("uv.exe"))
        .find(|cand| cand.is_file())
}

/// The app's single data root: `%LOCALAPPDATA%\Anima Studio` - the same
/// folder the NSIS installer puts the app itself in (its productName), so
/// install and user data live in one place. Tauri's identifier-based data
/// dir is deliberately unused: it scattered config/logs/datasets/venv
/// under %LOCALAPPDATA%\<identifier> instead. Pure core (LOCALAPPDATA
/// injected) so every branch is testable without the OS.
fn app_data_dir(local_appdata: Option<String>) -> Option<PathBuf> {
    let base = local_appdata?;
    let mut dir = PathBuf::from(base);
    dir.push("Anima Studio");
    Some(dir)
}

/// The app's data root from the process environment; None when LOCALAPPDATA
/// cannot be resolved (callers surface an error page instead of guessing).
fn app_data() -> Option<PathBuf> {
    app_data_dir(std::env::var("LOCALAPPDATA").ok())
}

/// `<app data>\logs`: one backend log per start (last 10 kept) + env-setup.log.
fn app_log_dir() -> Option<PathBuf> {
    app_data().map(|dir| dir.join("logs"))
}

/// Where the backend's datasets live, resolved by the shell and handed to
/// the backend as ANIMA_DATASETS_DIR (the backend falls back to the repo's
/// own datasets/ when the variable is absent). Source: the app's config
/// file <app data dir>\config.json (Windows: under %LOCALAPPDATA%), key
/// `dataset_dir`; relative paths resolve against the config dir.
/// Default: <app data dir>\datasets.
fn resolve_dataset_dir(app_data: &Path) -> PathBuf {
    let config = app_data.join("config.json");
    if let Ok(text) = std::fs::read_to_string(&config) {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(dir) = value.get("dataset_dir").and_then(serde_json::Value::as_str) {
                let path = PathBuf::from(dir);
                return if path.is_absolute() {
                    path
                } else {
                    app_data.join(path)
                };
            }
        }
    }
    app_data.join("datasets")
}

fn backend_base() -> String {
    format!("http://{BACKEND_HOST}:{BACKEND_PORT}")
}

/// One log file per backend start, under the app's log dir
/// (%LOCALAPPDATA%\Anima Studio\logs). The supervisor must drain
/// the child's stdout/stderr anyway (an undrained pipe blocks the backend
/// once the OS buffer fills); the bytes are tee'd here so a crash leaves
/// evidence - without this the backend output is discarded and any
/// post-training death is undiagnosable.
fn open_backend_log(generation: u32) -> Option<std::fs::File> {
    let dir = app_log_dir()?;
    std::fs::create_dir_all(&dir).ok()?;
    // Keep the last 10 backend logs; older ones are dead weight. Names sort
    // chronologically: fixed-width epoch stamp first, generation second.
    if let Ok(entries) = std::fs::read_dir(&dir) {
        let mut logs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("backend-") && n.ends_with(".log"))
            })
            .collect();
        logs.sort();
        for old in logs.iter().take(logs.len().saturating_sub(10)) {
            let _ = std::fs::remove_file(old);
        }
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    std::fs::File::create(dir.join(format!("backend-{stamp}-gen{generation}.log"))).ok()
}

/// Supervisor lifecycle marker (start, healthy, exit, respawn): the timeline
/// that tells a crash from an intentional shutdown.
fn log_line(log: &mut Option<std::fs::File>, line: &str) {
    if let Some(file) = log {
        let _ = writeln!(file, "{line}");
    }
}

fn tee_event(ev: &CommandEvent, log: &mut Option<std::fs::File>) {
    match (ev, log) {
        (CommandEvent::Stdout(bytes) | CommandEvent::Stderr(bytes), Some(file)) => {
            let _ = file.write_all(bytes);
        }
        (CommandEvent::Error(msg), Some(file)) => {
            let _ = writeln!(file, "[shell] {msg}");
        }
        _ => {}
    }
}

async fn probe_backend() -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(1))
        .build()
    else {
        return false;
    };
    client
        .get(format!("{}/api/health", backend_base()))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

/// Kills the child we spawned, if any. `mark` records the teardown as
/// intentional so the supervisor does not respawn it (tray Quit / app exit);
/// with `mark: false` it only clears a hung child out of the way.
/// taskkill /F /T takes the whole tree: a plain kill would orphan the Python
/// process holding the port (uv spawns Python as a child of its own).
fn teardown_child(app: &tauri::AppHandle, mark: bool) {
    if mark {
        SHUTTING_DOWN.store(true, Ordering::SeqCst);
    }
    let Some(child) = app.state::<Backend>().child.lock().expect("backend lock").take() else {
        return;
    };
    let pid = child.pid();
    let _ = app
        .shell()
        .command("taskkill")
        .args(["/F", "/T", "/PID", &pid.to_string()])
        .spawn();
}

/// Kills an in-flight environment sync (app quit or a retry that superseded
/// it), so neither is orphaned holding the venv.
fn kill_sync_child() {
    if let Some(pid) = SYNC_CHILD.lock().expect("sync lock").take() {
        let _ = StdCommand::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .status();
    }
}

fn env_setup_log_path() -> Option<PathBuf> {
    app_log_dir().map(|dir| dir.join("env-setup.log"))
}

/// Last ~2 KiB of a file, for error pages (the full log stays on disk).
fn log_tail(path: &Path) -> String {
    const MAX: u64 = 2048;
    let Ok(meta) = std::fs::metadata(path) else {
        return String::new();
    };
    let skip = meta.len().saturating_sub(MAX);
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    if file.seek(std::io::SeekFrom::Start(skip)).is_err() {
        return String::new();
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// The resolved runtime the backend runs from: root dir, uv executable,
/// whether the root is the installer's bundled copy (then the shell owns
/// the venv and syncs it before every start), and where that venv lives.
struct RuntimePlan {
    root: PathBuf,
    uv: PathBuf,
    bundled: bool,
    venv: Option<PathBuf>,
}

/// Drains one of uv's output pipes into the log and keeps its newest line
/// for the setup page's status.
fn spawn_tee_reader<R>(
    pipe: R,
    log: Arc<Mutex<std::fs::File>>,
    last_line: Arc<Mutex<String>>,
) -> std::thread::JoinHandle<()>
where
    R: Read + Send + 'static,
{
    std::thread::spawn(move || {
        // Line-based reads keep multi-byte characters intact across pipe
        // buffer boundaries (a fixed-size read can split one mid-char).
        let mut reader = std::io::BufReader::new(pipe);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if let Ok(mut file) = log.lock() {
                        let _ = file.write_all(line.as_bytes());
                    }
                    if !line.trim().is_empty() {
                        if let Ok(mut last) = last_line.lock() {
                            *last = line.trim_end().to_string();
                        }
                    }
                }
            }
        }
    })
}

/// One-time environment bootstrap for the bundled runtime: sync the
/// bundled pyproject/uv.lock into a venv under the app's data dir with
/// `uv sync --frozen`. uv's output is tee'd to env-setup.log and streamed
/// onto the setup page (the first run downloads the PyTorch/CUDA stack,
/// several GB, and the user must see that something is happening).
async fn sync_environment(
    app: &tauri::AppHandle,
    plan: &RuntimePlan,
    generation: u32,
) -> Result<(), String> {
    let venv = plan.venv.clone().expect("bundled plan carries a venv");
    let log_path = env_setup_log_path().ok_or("no app log dir for env-setup.log")?;
    if let Some(dir) = log_path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }

    let mut command = StdCommand::new(&plan.uv);
    command
        .current_dir(&plan.root)
        .arg("sync")
        .arg("--project")
        .arg(&plan.root)
        .arg("--frozen")
        .env("UV_PROJECT_ENVIRONMENT", &venv)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|e| format!("failed to run uv sync: {e}"))?;
    *SYNC_CHILD.lock().expect("sync lock") = Some(child.id());

    // Tee both pipes into the log and keep the newest line for the page.
    let log = Arc::new(Mutex::new(
        std::fs::File::create(&log_path)
            .map_err(|e| format!("cannot write {}: {e}", log_path.display()))?,
    ));
    if let Ok(mut file) = log.lock() {
        let _ = writeln!(
            file,
            "uv sync --project {} --frozen -> {}",
            plan.root.display(),
            venv.display()
        );
    }
    let last_line = Arc::new(Mutex::new(String::new()));
    let mut readers = Vec::new();
    if let Some(pipe) = child.stdout.take() {
        readers.push(spawn_tee_reader(pipe, Arc::clone(&log), Arc::clone(&last_line)));
    }
    if let Some(pipe) = child.stderr.take() {
        readers.push(spawn_tee_reader(pipe, Arc::clone(&log), Arc::clone(&last_line)));
    }

    let started = Instant::now();
    let mut tick = 0u32;
    let status = loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        if FORCE_QUIT.load(Ordering::SeqCst)
            || SHUTTING_DOWN.load(Ordering::SeqCst)
            || GENERATION.load(Ordering::SeqCst) != generation
        {
            kill_sync_child();
            for reader in readers {
                let _ = reader.join();
            }
            return Err("setup interrupted".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= SYNC_TIMEOUT {
                    kill_sync_child();
                    for reader in readers {
                        let _ = reader.join();
                    }
                    return Err(format!(
                        "uv sync did not finish within {} minutes - check your network \
                         connection and retry (log: {})",
                        SYNC_TIMEOUT.as_secs() / 60,
                        log_path.display()
                    ));
                }
                tick += 1;
                if tick % 4 == 0 {
                    // ~2s cadence: elapsed time + the newest uv output line.
                    let last = last_line
                        .lock()
                        .map(|l| l.clone())
                        .unwrap_or_default();
                    let elapsed = started.elapsed().as_secs();
                    eval_setup_status(
                        app,
                        &format!(
                            "uv sync running ({}m{:02}s) - {}\nLog: {}",
                            elapsed / 60,
                            elapsed % 60,
                            last,
                            log_path.display()
                        ),
                    );
                }
            }
            Err(e) => {
                for reader in readers {
                    let _ = reader.join();
                }
                return Err(format!("failed to watch uv sync: {e}"));
            }
        }
    };
    for reader in readers {
        let _ = reader.join();
    }
    *SYNC_CHILD.lock().expect("sync lock") = None;

    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "uv sync failed ({status}). Last output:\n{}\nFull log: {}",
            log_tail(&log_path),
            log_path.display()
        ))
    }
}

/// Starts the backend child and returns its event stream. The caller owns
/// the stream: it closes (recv() -> None) exactly when the child exits.
fn spawn_child(
    app: &tauri::AppHandle,
    plan: &RuntimePlan,
) -> Result<tauri::async_runtime::Receiver<CommandEvent>, String> {
    if !plan.root.join("scripts/train.py").is_file() {
        return Err(format!(
            "no scripts/train.py under {} - the runtime root is missing its training entry point",
            plan.root.display()
        ));
    }
    // The shell owns the dataset location (config file / app data default);
    // the backend reads it from the environment and falls back to the
    // repo's datasets/ when the variable is absent.
    let datasets = app_data().map(|dir| {
        let resolved = resolve_dataset_dir(&dir);
        let _ = std::fs::create_dir_all(&resolved);
        resolved
    });
    let mut command = app.shell().command(plan.uv.clone());
    command = command.current_dir(&plan.root);
    if plan.bundled {
        // Bundled runtime: the frozen lock is never rewritten (the install
        // copy stays pristine) and the venv lives under the app's data dir.
        let venv = plan.venv.as_ref().expect("bundled plan carries a venv");
        command = command
            .args(["run", "--frozen", "-m", "app.backend.main"])
            .env("UV_PROJECT_ENVIRONMENT", venv.as_os_str());
    } else {
        // Dev checkout: plain `uv run` maintains the repo's own .venv.
        command = command.args(["run", "-m", "app.backend.main"]);
    }
    if let Some(dir) = datasets {
        command = command.env("ANIMA_DATASETS_DIR", dir);
    }
    let (events, child) = command
        .spawn()
        .map_err(|e| format!("failed to start backend: {e}"))?;
    *app.state::<Backend>().child.lock().expect("backend lock") = Some(child);
    Ok(events)
}

fn navigate_to_app(app: &tauri::AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&format!("window.location.href = '{BACKEND_URL}'"));
    }
}

/// Replaces the webview content with the given HTML.
fn eval_html(app: &tauri::AppHandle, html: &str) {
    let script = format!(
        "document.open();document.write({});document.close();",
        serde_json::to_string(html).unwrap_or_default()
    );
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&script);
    }
}

/// Replaces the webview content with a fatal-error page offering Retry.
fn show_backend_error(app: &tauri::AppHandle, message: &str) {
    let escaped = message
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let html = format!(
        r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>
html,body{{height:100%;margin:0;background:#0d1117;color:#c9d1d9;font-family:system-ui,sans-serif}}
body{{display:flex;align-items:center;justify-content:center}}
.box{{max-width:600px;padding:24px;text-align:center;display:flex;flex-direction:column;gap:14px}}
h1{{margin:0;font-size:16px;color:#f85149}}
pre{{margin:0;white-space:pre-wrap;text-align:left;background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 12px;font-size:12px;color:#8b949e}}
button{{cursor:pointer;background:#238636;color:#fff;border:0;border-radius:6px;padding:8px 20px;font-size:14px}}
p{{margin:0;color:#8b949e;font-size:12px}}
</style></head><body><div class="box">
<h1>Anima Studio backend failed to start</h1>
<pre>{escaped}</pre>
<button onclick="if(window.__TAURI__){{window.__TAURI__.core.invoke('retry_backend').catch(function(e){{alert(e)}})}}">Retry</button>
<p>Check the logs under %LOCALAPPDATA%\Anima Studio\logs (backend-*.log, env-setup.log), then Retry. You can also quit from the tray icon and restart the app.</p>
</div></body></html>"#
    );
    eval_html(app, &html);
}

/// uv is a hard requirement - it owns the whole Python environment. A
/// dedicated page with install instructions instead of a generic backend
/// error: the fix is always "install uv", so say exactly that.
fn show_uv_missing_page(app: &tauri::AppHandle) {
    let html = r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>
html,body{height:100%;margin:0;background:#0d1117;color:#c9d1d9;font-family:system-ui,sans-serif}
body{display:flex;align-items:center;justify-content:center}
.box{max-width:640px;padding:24px;text-align:center;display:flex;flex-direction:column;gap:14px}
h1{margin:0;font-size:16px;color:#d29922}
p{margin:0;color:#8b949e;font-size:13px;line-height:1.6}
pre{margin:0;white-space:pre-wrap;text-align:left;background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 12px;font-size:12px;color:#c9d1d9}
button{cursor:pointer;background:#238636;color:#fff;border:0;border-radius:6px;padding:8px 20px;font-size:14px;align-self:center}
</style></head><body><div class="box">
<h1>uv is required</h1>
<p>Anima Studio uses <strong>uv</strong> (Astral's Python package manager) to set up and manage its Python environment, but it was not found on this system.</p>
<p>Install uv with either command below, then press Retry - or restart Anima Studio if the installer only updated your PATH:</p>
<pre>winget install --id=astral-sh.uv -e

powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"</pre>
<button onclick="if(window.__TAURI__){window.__TAURI__.core.invoke('retry_backend').catch(function(e){alert(e)})}">Retry</button>
<p>More options: https://docs.astral.sh/uv/getting-started/installation/</p>
</div></body></html>"#;
    eval_html(app, html);
}

/// First-launch environment bootstrap page. The venv sync downloads the
/// PyTorch/CUDA stack (several GB, once), so the status line tracks uv's
/// output live - a frozen-looking page for minutes reads as a hang.
fn show_setup_page(app: &tauri::AppHandle, _log_path: &Path) {
    let html = r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>
html,body{height:100%;margin:0;background:#0d1117;color:#c9d1d9;font-family:system-ui,sans-serif}
body{display:flex;align-items:center;justify-content:center}
.box{max-width:640px;padding:24px;text-align:center;display:flex;flex-direction:column;gap:14px;align-items:center}
h1{margin:0;font-size:16px}
.spin{width:28px;height:28px;border:3px solid #21262d;border-top-color:#58a6ff;border-radius:50%;animation:r 0.9s linear infinite}
@keyframes r{to{transform:rotate(1turn)}}
pre{margin:0;white-space:pre-wrap;text-align:left;width:100%;box-sizing:border-box;background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 12px;font-size:12px;color:#8b949e;min-height:3.5em}
p{margin:0;color:#8b949e;font-size:12px;line-height:1.6}
</style></head><body><div class="box">
<h1>Setting up the Python environment</h1>
<div class="spin"></div>
<pre id="setup-status">Starting uv sync…</pre>
<p>First launch only: uv installs the PyTorch/CUDA stack into a private environment
(about 3-4&nbsp;GB download, several GB on disk). Later launches start in seconds.</p>
</div>
<script>
window.__setSetupStatus = function (text) {
  var el = document.getElementById('setup-status');
  if (el) { el.textContent = text; }
};
</script>
</body></html>"#;
    eval_html(app, html);
}

/// Pushes a status line onto the setup page (no-op once the app has
/// navigated away from it).
fn eval_setup_status(app: &tauri::AppHandle, status: &str) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&format!(
            "window.__setSetupStatus && window.__setSetupStatus({});",
            serde_json::to_string(status).unwrap_or_default()
        ));
    }
}

/// Polls /api/health for up to ~60s while watching the child's event stream.
/// True once the backend is responsive; false if the child exited first
/// (channel closed) or the deadline passed.
async fn wait_healthy(
    events: &mut tauri::async_runtime::Receiver<CommandEvent>,
    log: &mut Option<std::fs::File>,
) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    else {
        return false;
    };
    let url = format!("{}/api/health", backend_base());
    for _ in 0..120 {
        if client.get(&url).send().await.is_ok_and(|r| r.status().is_success()) {
            return true;
        }
        // Wait up to 500ms for a child event; a closed channel means the
        // child exited while we were probing.
        match tokio::time::timeout(Duration::from_millis(500), events.recv()).await {
            Ok(None) => return false,
            Ok(Some(ev)) => tee_event(&ev, log),
            Err(_) => {}
        }
    }
    false
}

/// Owns one backend child: waits for it to become healthy, loads the app,
/// then watches it exit and respawns with backoff. Returns when its
/// generation goes stale (replaced by a retry) or shutdown is marked (quit).
async fn supervise(
    app: tauri::AppHandle,
    generation: u32,
    mut events: tauri::async_runtime::Receiver<CommandEvent>,
    plan: RuntimePlan,
) {
    loop {
        if FORCE_QUIT.load(Ordering::SeqCst) || SHUTTING_DOWN.load(Ordering::SeqCst) {
            return;
        }
        if GENERATION.load(Ordering::SeqCst) != generation {
            return;
        }
        let mut log = open_backend_log(generation);
        log_line(&mut log, &format!("backend start (generation {generation})"));
        let healthy_at = if wait_healthy(&mut events, &mut log).await {
            Some(Instant::now())
        } else {
            None
        };
        if GENERATION.load(Ordering::SeqCst) != generation || SHUTTING_DOWN.load(Ordering::SeqCst) {
            return;
        }
        if let Some(at) = healthy_at {
            log_line(&mut log, "backend healthy; loading the app");
            navigate_to_app(&app);
            // Drain the stream until the child exits; an undrained stdout
            // pipe blocks the backend once the OS buffer fills. The bytes
            // are tee'd to the log so a crash leaves evidence.
            while let Some(ev) = events.recv().await {
                tee_event(&ev, &mut log);
            }
            log_line(&mut log, "backend child exited");
            if GENERATION.load(Ordering::SeqCst) != generation
                || SHUTTING_DOWN.load(Ordering::SeqCst)
            {
                return;
            }
            if at.elapsed() >= HEALTHY_ENOUGH {
                app.state::<Backend>().failed_starts.store(0, Ordering::SeqCst);
            }
        } else {
            // Never became healthy (child died, or hung past the deadline):
            // clear the child slot so the respawn can take the port.
            log_line(&mut log, "backend never became healthy; clearing the child");
            teardown_child(&app, false);
        }
        let attempt = app.state::<Backend>().failed_starts.fetch_add(1, Ordering::SeqCst) + 1;
        if attempt > MAX_FAILED_STARTS {
            log_line(&mut log, &format!("giving up after {MAX_FAILED_STARTS} failed starts"));
            show_backend_error(
                &app,
                &format!(
                    "the backend died {MAX_FAILED_STARTS} times in a row without staying up. \
                     Check that uv is installed and that nothing else holds port {BACKEND_PORT}."
                ),
            );
            return;
        }
        // Backoff: 2s, 4s, 8s.
        let backoff = 2u64.pow(attempt.min(3));
        log_line(&mut log, &format!("respawning in {backoff}s (failed start {attempt})"));
        tokio::time::sleep(Duration::from_secs(backoff)).await;
        if FORCE_QUIT.load(Ordering::SeqCst)
            || SHUTTING_DOWN.load(Ordering::SeqCst)
            || GENERATION.load(Ordering::SeqCst) != generation
        {
            return;
        }
        match spawn_child(&app, &plan) {
            Ok(rx) => events = rx,
            Err(e) => {
                log_line(&mut log, &format!("spawn failed: {e}"));
                show_backend_error(&app, &e);
                return;
            }
        }
    }
}

/// The whole startup path: adopt a backend that is already listening, or
/// resolve the runtime root, make sure uv is there, bootstrap the venv
/// (bundled installs only), then hand the child to the supervisor.
async fn start_flow(app: tauri::AppHandle, generation: u32) {
    // A backend already listening (started manually, or left over by an
    // instance that was force-killed): adopt it instead of fighting for
    // the port. Quit then leaves that process alone.
    if probe_backend().await {
        navigate_to_app(&app);
        return;
    }
    let Some((root, source)) = runtime_root(&app) else {
        show_backend_error(
            &app,
            "no usable runtime found: ANIMA_ROOT is not set, the current directory is not the \
             anima-lora-trainer repo, and the runtime bundled with the installer is missing. \
             Reinstall Anima Studio.",
        );
        return;
    };
    let bundled = source == RootSource::Bundled;
    let Some(uv) = find_uv() else {
        show_uv_missing_page(&app);
        return;
    };
    let mut venv = None;
    if bundled {
        // The venv lives in the app's data dir (== the install dir): the
        // NSIS upgrade overwrites the installed files but leaves the data
        // subdirs (venv, datasets, logs) alone, and `uv sync` keeps it current.
        let Some(data) = app_data() else {
            show_backend_error(
                &app,
                "no app data directory - cannot create the Python environment",
            );
            return;
        };
        let dir = data.join("venv");
        let _ = std::fs::create_dir_all(&dir);
        venv = Some(dir);
    }
    let plan = RuntimePlan {
        root,
        uv,
        bundled,
        venv: venv.clone(),
    };
    if bundled {
        if let Some(log_path) = env_setup_log_path() {
            show_setup_page(&app, &log_path);
        }
        if let Err(e) = sync_environment(&app, &plan, generation).await {
            // A quit or a superseding retry ends the sync on purpose; only
            // real failures reach the user as an error page.
            if !FORCE_QUIT.load(Ordering::SeqCst)
                && !SHUTTING_DOWN.load(Ordering::SeqCst)
                && GENERATION.load(Ordering::SeqCst) == generation
            {
                show_backend_error(&app, &e);
            }
            return;
        }
    }
    if FORCE_QUIT.load(Ordering::SeqCst)
        || SHUTTING_DOWN.load(Ordering::SeqCst)
        || GENERATION.load(Ordering::SeqCst) != generation
    {
        return;
    }
    match spawn_child(&app, &plan) {
        Ok(events) => supervise(app, generation, events, plan).await,
        Err(e) => show_backend_error(&app, &e),
    }
}

/// Starts a full startup generation: bump the counter (retiring any older
/// supervisor), clear the previous child and sync, then run the flow.
fn start(app: tauri::AppHandle) {
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    SHUTTING_DOWN.store(false, Ordering::SeqCst);
    app.state::<Backend>().failed_starts.store(0, Ordering::SeqCst);
    teardown_child(&app, false);
    kill_sync_child();
    tauri::async_runtime::spawn(async move {
        start_flow(app, generation).await;
    });
}

/// Tray/menu retry entry point: a fresh full startup generation.
#[tauri::command]
fn retry_backend(app: tauri::AppHandle) {
    start(app);
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(
            tauri_plugin_single_instance::init(|app, _args, _cwd| {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.unminimize();
                    let _ = win.show();
                    let _ = win.set_focus();
                }
            }),
        )
        .manage(Backend {
            child: Mutex::new(None),
            failed_starts: AtomicU32::new(0),
        })
        .invoke_handler(tauri::generate_handler![retry_backend])
        .on_window_event(|window, event| {
            // On Windows the app-level ExitRequested fires only after the
            // last window is already destroyed - too late to keep it.
            // Intercept the window's own close request instead: while jobs
            // run, prevent the close and minimize; otherwise the window is
            // destroyed, the app exits, and the backend is torn down.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if !FORCE_QUIT.load(Ordering::SeqCst) && has_active_jobs() {
                    api.prevent_close();
                    let _ = window.minimize();
                }
            }
        })
        .setup(|app| {
            let handle = app.handle().clone();

            // The window is built here rather than declared in
            // tauri.conf.json for one reason: its webview's data_directory
            // (the WebView2 EBWebView cache) must live under the unified
            // app data root. Tauri forces it under the identifier's app
            // data dir unless already set, and the config only accepts
            // paths relative to %LOCALAPPDATA%\<window label> - neither
            // can reach %LOCALAPPDATA%\Anima Studio.
            let mut window = tauri::webview::WebviewWindowBuilder::new(
                app,
                "main",
                tauri::WebviewUrl::App("index.html".into()),
            )
            .title("Anima Studio")
            .inner_size(1280.0, 800.0)
            .min_inner_size(900.0, 560.0)
            .visible(true);
            if let Some(dir) = app_data() {
                window = window.data_directory(dir.join("EBWebView"));
            }
            let _window = window.build()?;

            let show = MenuItem::with_id(app, "show", "Show", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &quit])?;
            let _tray = tauri::tray::TrayIconBuilder::with_id("main-tray")
                .icon(Image::from_bytes(include_bytes!("../icons/icon.png")).expect("tray icon"))
                .tooltip("Anima Studio")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.unminimize();
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    }
                    "quit" => {
                        FORCE_QUIT.store(true, Ordering::SeqCst);
                        teardown_child(app, true);
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(win) = app.get_webview_window("main") {
                            // Restore only: the window never goes to the
                            // tray, so there is nothing to hide here.
                            if win.is_minimized().unwrap_or(false) {
                                let _ = win.unminimize();
                            } else if !win.is_visible().unwrap_or(false) {
                                let _ = win.show();
                            }
                            let _ = win.set_focus();
                        }
                    }
                })
                .build(app)?;

            start(handle);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("tauri build")
        .run(|app, event| match event {
            tauri::RunEvent::ExitRequested { api, .. } => {
                // Window close requests an exit: quit unless jobs are still
                // running - in which case minimize, never hide to the tray.
                if !FORCE_QUIT.load(Ordering::SeqCst) && has_active_jobs() {
                    api.prevent_exit();
                    if let Some(win) = app.get_webview_window("main") {
                        let _ = win.minimize();
                    }
                }
            }
            tauri::RunEvent::Exit => {
                teardown_child(app, true);
                kill_sync_child();
            }
            _ => {}
        });
}

#[cfg(test)]
mod tests {
    use super::{app_data_dir, find_uv_in, pick_root, resolve_dataset_dir, RootSource};
    use std::path::{Path, PathBuf};

    /// Fresh temp dir standing in for the app data dir; unique per test so
    /// cargo's parallel test threads never share one.
    fn temp_app_data(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("anima-studio-cfg-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp app data dir");
        dir
    }

    #[test]
    fn app_data_dir_is_anima_studio_under_local_appdata() {
        let dir = app_data_dir(Some(r"C:\Users\test\AppData\Local".to_string()));
        assert_eq!(
            dir,
            Some(PathBuf::from(r"C:\Users\test\AppData\Local\Anima Studio"))
        );
    }

    #[test]
    fn app_data_dir_requires_local_appdata() {
        assert_eq!(app_data_dir(None), None);
    }

    #[test]
    fn default_is_app_data_datasets() {
        let app_data = temp_app_data("default");
        assert_eq!(resolve_dataset_dir(&app_data), app_data.join("datasets"));
        std::fs::remove_dir_all(&app_data).ok();
    }

    #[test]
    fn config_absolute_dir_wins() {
        let app_data = temp_app_data("abs");
        let target = std::env::temp_dir().join("anima-studio-cfg-target");
        let cfg = serde_json::json!({"dataset_dir": target.to_str().expect("utf-8 path")});
        std::fs::write(app_data.join("config.json"), cfg.to_string()).expect("write config");
        assert_eq!(resolve_dataset_dir(&app_data), target);
        std::fs::remove_dir_all(&app_data).ok();
    }

    #[test]
    fn config_relative_dir_resolves_against_config_dir() {
        let app_data = temp_app_data("rel");
        std::fs::write(
            app_data.join("config.json"),
            r#"{"dataset_dir": "my-datasets"}"#,
        )
        .expect("write config");
        assert_eq!(resolve_dataset_dir(&app_data), app_data.join("my-datasets"));
        std::fs::remove_dir_all(&app_data).ok();
    }

    #[test]
    fn malformed_config_falls_back_to_default() {
        let app_data = temp_app_data("bad");
        std::fs::write(app_data.join("config.json"), "{not json").expect("write config");
        assert_eq!(resolve_dataset_dir(&app_data), app_data.join("datasets"));
        std::fs::remove_dir_all(&app_data).ok();
    }

    #[test]
    fn config_without_dataset_dir_falls_back_to_default() {
        let app_data = temp_app_data("empty");
        std::fs::write(app_data.join("config.json"), r#"{"other": 1}"#)
            .expect("write config");
        assert_eq!(resolve_dataset_dir(&app_data), app_data.join("datasets"));
        std::fs::remove_dir_all(&app_data).ok();
    }

    /// Builds a directory that passes is_runtime_root().
    fn fake_runtime_root(name: &str) -> PathBuf {
        let dir = temp_app_data(name);
        std::fs::create_dir_all(dir.join("scripts")).expect("scripts dir");
        std::fs::write(dir.join("scripts/train.py"), "").expect("train.py");
        std::fs::write(dir.join("pyproject.toml"), "").expect("pyproject");
        std::fs::write(dir.join("uv.lock"), "").expect("uv.lock");
        dir
    }

    #[test]
    fn pick_root_prefers_env_override() {
        let (root, source) = pick_root(
            Some(r"C:\elsewhere".to_string()),
            Path::new(r"C:\repo"),
            &[],
            Path::new(r"C:\default"),
        )
        .expect("env root");
        assert_eq!(source, RootSource::Env);
        assert_eq!(root, PathBuf::from(r"C:\elsewhere"));
    }

    #[test]
    fn pick_root_falls_through_cwd_candidates_default() {
        let cwd = fake_runtime_root("root-cwd");
        let bundled = fake_runtime_root("root-bundled");
        let empty = temp_app_data("root-empty");

        let (root, source) =
            pick_root(None, &cwd, &[bundled.clone()], Path::new(r"C:\nope")).expect("cwd root");
        assert_eq!(source, RootSource::Cwd);
        assert_eq!(root, cwd);

        // A cwd that is not a runtime root falls through to the candidates.
        let (root, source) =
            pick_root(None, &empty, &[bundled.clone()], Path::new(r"C:\nope")).expect("bundled");
        assert_eq!(source, RootSource::Bundled);
        assert_eq!(root, bundled);

        // The machine default is the last resort.
        let (root, source) = pick_root(None, &empty, &[], &cwd).expect("default root");
        assert_eq!(source, RootSource::Default);
        assert_eq!(root, cwd);

        // Nothing usable anywhere.
        assert!(pick_root(None, &empty, &[], Path::new(r"C:\nope")).is_none());

        for dir in [&cwd, &bundled, &empty] {
            std::fs::remove_dir_all(dir).ok();
        }
    }

    #[test]
    fn find_uv_in_only_matches_uv_exe() {
        let dir = temp_app_data("uv-bin");
        assert_eq!(find_uv_in(&[dir.clone()]), None);
        std::fs::write(dir.join("uv.exe"), "").expect("fake uv");
        assert_eq!(find_uv_in(&[dir.clone()]), Some(dir.join("uv.exe")));
        std::fs::remove_dir_all(&dir).ok();
    }
}