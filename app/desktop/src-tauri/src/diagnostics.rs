//! Support-bundle export for the pre-backend error pages (0.13).

use std::process::{Command as StdCommand, Stdio};

use crate::console::hide_console;
use crate::runtime::{app_data, find_uv, runtime_root, RootSource};

/// Diagnostics export for the backend error page (0.13): runs the
/// `app.backend.diagnostics` CLI on the same runtime the backend uses
/// (bundled venv or dev checkout) and answers with the bundle path. It
/// works exactly when the server will not start - which is when a
/// support request needs the zip most.
#[tauri::command]
pub(crate) async fn export_diagnostics(app: tauri::AppHandle) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || export_diagnostics_blocking(app))
        .await
        .map_err(|e| format!("diagnostics export could not run: {e}"))?
}

fn export_diagnostics_blocking(app: tauri::AppHandle) -> Result<String, String> {
    let Some((root, source)) = runtime_root(&app) else {
        return Err("no usable runtime found - cannot run the diagnostics export".into());
    };
    let bundled = source == RootSource::Bundled;
    let Some(uv) = find_uv() else {
        return Err("uv is not installed - cannot run the diagnostics export".into());
    };
    let mut command = StdCommand::new(&uv);
    command.current_dir(&root);
    if bundled {
        command.args(["run", "--frozen", "-m", "app.backend.diagnostics"]);
        if let Some(dir) = app_data() {
            command.env("UV_PROJECT_ENVIRONMENT", dir.join("venv"));
        }
    } else {
        command.args(["run", "-m", "app.backend.diagnostics"]);
    }
    if let Some(dir) = app_data() {
        command.env("ANIMA_DATA_DIR", dir);
    }
    command.env("ANIMA_APP_VERSION", env!("CARGO_PKG_VERSION"));
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_console(&mut command);
    let output = command
        .output()
        .map_err(|e| format!("failed to run the diagnostics export: {e}"))?;
    if !output.status.success() {
        let tail = String::from_utf8_lossy(&output.stderr);
        let tail = tail.trim();
        let detail = if tail.is_empty() {
            format!("exit code {}", output.status.code().unwrap_or(-1))
        } else {
            tail.to_string()
        };
        return Err(format!("diagnostics export failed: {detail}"));
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() {
        return Err("diagnostics export produced no bundle path".into());
    }
    Ok(path)
}
