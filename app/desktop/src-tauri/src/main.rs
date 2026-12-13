#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;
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
const DEFAULT_REPO: &str = r"C:\Dev\anima-lora-trainer";
/// Consecutive failed starts before the app gives up and shows the error page.
const MAX_FAILED_STARTS: u32 = 3;
/// A start that stays healthy at least this long does not count towards
/// MAX_FAILED_STARTS (an occasional crash after real uptime is worth
/// respawning for, indefinitely).
const HEALTHY_ENOUGH: Duration = Duration::from_secs(30);

/// Set only by the tray "Quit" item: the ExitRequested handler must not
/// prevent this one.
static FORCE_QUIT: AtomicBool = AtomicBool::new(false);

/// Set when teardown_child() removes a child we spawned, so the supervisor
/// can tell an intentional shutdown from a crash.
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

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
    let Ok(resp) = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(1))
        .build()
        .and_then(|client| client.get(&url).send())
    else {
        return false;
    };
    let Ok(jobs) = resp.json::<Vec<serde_json::Value>>() else {
        return false;
    };
    jobs.iter().any(|j| {
        j.get("status")
            .and_then(|s| s.as_str())
            .is_some_and(|s| s == "starting" || s == "running")
    })
}

/// Where the Python repo lives: ANIMA_ROOT wins, then a repo found in the
/// current dir, then the machine default.
fn repo_root() -> PathBuf {
    if let Ok(root) = std::env::var("ANIMA_ROOT") {
        return PathBuf::from(root);
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    if cwd.join("scripts/train.py").is_file() {
        return cwd;
    }
    PathBuf::from(DEFAULT_REPO)
}

/// Where the backend's datasets live, resolved by the shell and handed to
/// the backend as ANIMA_DATASETS_DIR (the backend falls back to the repo's
/// own datasets/ when the variable is absent). Source: the app's config
/// file <app data dir>\config.json (Windows: %LOCALAPPDATA%\dev.maxkr.
/// anima-studio\), key `dataset_dir`; relative paths resolve against the
/// config dir. Default: <app data dir>\datasets.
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
/// (%LOCALAPPDATA%\dev.maxkr.anima-studio\logs). The supervisor must drain
/// the child's stdout/stderr anyway (an undrained pipe blocks the backend
/// once the OS buffer fills); the bytes are tee'd here so a crash leaves
/// evidence - without this the backend output is discarded and any
/// post-training death is undiagnosable.
fn open_backend_log(app: &tauri::AppHandle, generation: u32) -> Option<std::fs::File> {
    let dir = app.path().app_log_dir().ok()?;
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

/// Starts the backend child and returns its event stream. The caller owns
/// the stream: it closes (recv() -> None) exactly when the child exits.
fn spawn_child(
    app: &tauri::AppHandle,
) -> Result<tauri::async_runtime::Receiver<CommandEvent>, String> {
    let root = repo_root();
    if !root.join("scripts/train.py").is_file() {
        return Err(format!(
            "no scripts/train.py under {} - set ANIMA_ROOT to the anima-lora-trainer repo",
            root.display()
        ));
    }
    // The shell owns the dataset location (config file / AppData default);
    // the backend reads it from the environment and falls back to the
    // repo's datasets/ when the variable is absent. Local, not roaming:
    // datasets are large machine-local data (app_data_dir() is %APPDATA%).
    let datasets = app.path().app_local_data_dir().ok().map(|dir| {
        let resolved = resolve_dataset_dir(&dir);
        let _ = std::fs::create_dir_all(&resolved);
        resolved
    });
    let mut command = app.shell().command("uv");
    command = command
        .current_dir(&root)
        .args(["run", "-m", "app.backend.main"]);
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
<p>Requires uv on PATH and ANIMA_ROOT pointing at the anima-lora-trainer repo. You can also quit from the tray icon and restart the app.</p>
</div></body></html>"#
    );
    if let Some(win) = app.get_webview_window("main") {
        let script = format!(
            "document.open();document.write({});document.close();",
            serde_json::to_string(&html).unwrap_or_default()
        );
        let _ = win.eval(&script);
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
) {
    loop {
        if FORCE_QUIT.load(Ordering::SeqCst) || SHUTTING_DOWN.load(Ordering::SeqCst) {
            return;
        }
        if GENERATION.load(Ordering::SeqCst) != generation {
            return;
        }
        let mut log = open_backend_log(&app, generation);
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
        match spawn_child(&app) {
            Ok(rx) => events = rx,
            Err(e) => {
                log_line(&mut log, &format!("spawn failed: {e}"));
                show_backend_error(&app, &e);
                return;
            }
        }
    }
}

/// Tray/menu retry entry point: replaces whatever child is around with a
/// fresh generation and supervises it again.
#[tauri::command]
fn retry_backend(app: tauri::AppHandle) {
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    SHUTTING_DOWN.store(false, Ordering::SeqCst);
    app.state::<Backend>().failed_starts.store(0, Ordering::SeqCst);
    teardown_child(&app, false);
    match spawn_child(&app) {
        Ok(events) => {
            tauri::async_runtime::spawn(supervise(app, generation, events));
        }
        Err(e) => show_backend_error(&app, &e),
    }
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

            tauri::async_runtime::spawn(async move {
                // A backend already listening (started manually, or left
                // over by an instance that was force-killed): adopt it
                // instead of fighting for the port. Quit then leaves that
                // process alone.
                if probe_backend().await {
                    navigate_to_app(&handle);
                    return;
                }
                let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
                match spawn_child(&handle) {
                    Ok(events) => supervise(handle, generation, events).await,
                    Err(e) => show_backend_error(&handle, &e),
                }
            });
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
            }
            _ => {}
        });
}

#[cfg(test)]
mod tests {
    use super::resolve_dataset_dir;
    use std::path::PathBuf;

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
        std::fs::write(app_data.join("config.json"), r#"{"other": 1}"#).expect("write config");
        assert_eq!(resolve_dataset_dir(&app_data), app_data.join("datasets"));
        std::fs::remove_dir_all(&app_data).ok();
    }
}