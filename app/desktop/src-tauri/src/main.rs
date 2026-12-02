#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{
    image::Image,
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconEvent},
    Manager,
};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::ShellExt;

const BACKEND_HOST: &str = "127.0.0.1";
const BACKEND_PORT: u16 = 10200;
const BACKEND_URL: &str = "http://127.0.0.1:10200/";
const DEFAULT_REPO: &str = r"C:\Dev\anima-lora-trainer";

/// Set only by the tray "Quit" item: the ExitRequested handler must not
/// prevent this one.
static FORCE_QUIT: AtomicBool = AtomicBool::new(false);

/// True if the backend reports a job still starting/running. Jobs (downloads,
/// training, prep) outlive the window: closing it must not kill their process
/// tree, so the app stays in the tray while work is in flight.
fn has_active_jobs() -> bool {
    let url = format!("http://{BACKEND_HOST}:{BACKEND_PORT}/api/jobs");
    let Ok(resp) = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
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

struct Backend(Mutex<Option<CommandChild>>);

fn kill_backend(app: &tauri::AppHandle) {
    let Some(child) = app
        .state::<Backend>()
        .0
        .lock()
        .expect("backend lock")
        .take()
    else {
        return;
    };
    let pid = child.pid();
    // Kill the whole tree (uv -> python -> training): a plain kill would
    // orphan the Python process holding the port.
    let _ = app
        .shell()
        .command("taskkill")
        .args(["/F", "/T", "/PID", &pid.to_string()])
        .spawn();
}

fn spawn_backend(app: &tauri::AppHandle) -> Result<(), String> {
    let root = repo_root();
    if !root.join("scripts/train.py").is_file() {
        return Err(format!(
            "no scripts/train.py under {} - set ANIMA_ROOT to the anima-lora-trainer repo",
            root.display()
        ));
    }
    let (mut events, child) = app
        .shell()
        .command("uv")
        .current_dir(&root)
        .args(["run", "-m", "app.backend.main"])
        .spawn()
        .map_err(|e| format!("failed to start backend: {e}"))?;
    *app
        .state::<Backend>()
        .0
        .lock()
        .expect("backend lock") = Some(child);

    // Drain the event channel: an undrained stdout pipe blocks the backend
    // once the OS buffer fills.
    tauri::async_runtime::spawn(async move {
        while events.recv().await.is_some() {}
    });
    Ok(())
}

async fn wait_for_backend(app: tauri::AppHandle) {
    let url = format!("http://{BACKEND_HOST}:{BACKEND_PORT}/api/health");
    let client = reqwest::Client::new();
    // uv + fastapi import can take a while on a cold venv.
    for _ in 0..120 {
        if client.get(&url).send().await.is_ok_and(|r| r.status().is_success()) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&format!("window.location.href = '{BACKEND_URL}'"));
    }
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(
            tauri_plugin_single_instance::init(|app, _args, _cwd| {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.set_focus();
                }
            }),
        )
        .manage(Backend(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();

            let show = MenuItem::with_id(app, "show", "Show", true, None::<&str>)?;
            let hide = MenuItem::with_id(app, "hide", "Hide", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &hide, &quit])?;
            let _tray = tauri::tray::TrayIconBuilder::with_id("main-tray")
                .icon(Image::from_bytes(include_bytes!("../icons/icon.png")).expect("tray icon"))
                .tooltip("Anima Studio")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    }
                    "hide" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.hide();
                        }
                    }
                    "quit" => {
                        FORCE_QUIT.store(true, Ordering::SeqCst);
                        kill_backend(app);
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
                            let visible = win.is_visible().unwrap_or(false);
                            if visible {
                                let _ = win.hide();
                            } else {
                                let _ = win.show();
                                let _ = win.set_focus();
                            }
                        }
                    }
                })
                .build(app)?;

            if let Err(e) = spawn_backend(&handle) {
                eprintln!("anima-studio: {e}");
                if let Some(win) = handle.get_webview_window("main") {
                    let _ = win.set_title("Anima Studio - backend failed");
                }
            } else {
                tauri::async_runtime::spawn(async move {
                    wait_for_backend(handle).await;
                });
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("tauri build")
        .run(|app, event| match event {
            tauri::RunEvent::ExitRequested { api, .. } => {
                // Window close requests an exit; while jobs are still
                // running, refuse it and hide instead, so the process tree
                // (and the downloads/training) keeps going in the tray.
                if !FORCE_QUIT.load(Ordering::SeqCst) && has_active_jobs() {
                    api.prevent_exit();
                    if let Some(win) = app.get_webview_window("main") {
                        let _ = win.hide();
                    }
                }
            }
            tauri::RunEvent::Exit => {
                kill_backend(app);
            }
            _ => {}
        });
}
