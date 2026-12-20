#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

use tauri::{
    image::Image,
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconEvent},
    Manager,
};

mod diagnostics;
mod health;
mod pages;
mod runtime;
mod state;
mod supervisor;

use diagnostics::export_diagnostics;
use runtime::{app_data, has_active_jobs};
use state::{Backend, FORCE_QUIT};
use supervisor::{kill_sync_child, start, teardown_child};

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
        .invoke_handler(tauri::generate_handler![retry_backend, export_diagnostics])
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
