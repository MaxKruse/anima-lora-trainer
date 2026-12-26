//! Runtime location, app paths, logging and health checks for the supervisor.

use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use tauri::Manager;
use tauri_plugin_shell::process::CommandEvent;

use crate::health;

pub(crate) const BACKEND_HOST: &str = "127.0.0.1";
pub(crate) const BACKEND_PORT: u16 = 10200;
pub(crate) const BACKEND_URL: &str = "http://127.0.0.1:10200/";

/// Backend URL with a per-launch query parameter: a fresh document URL makes
/// WebView2 fetch the current index.html instead of replaying a heuristically
/// cached older page after an in-place upgrade.
pub(crate) fn backend_url_uncached() -> String {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    format!("{BACKEND_URL}?v={millis}")
}
/// Health probe timeout. On Windows an unbound loopback port can take about
/// two seconds to refuse a connection; a shorter timeout would misclassify
/// "nothing is listening" as a hung foreign listener and block startup.
pub(crate) const PROBE_TIMEOUT: Duration = Duration::from_secs(3);
/// Debug-only last-resort root for dev machines that keep the repo at the
/// historical location. Release builds resolve only ANIMA_ROOT, bundled
/// resources or a runtime-root CWD - never the build machine's checkout.
#[cfg(debug_assertions)]
fn default_root() -> Option<PathBuf> {
    Some(PathBuf::from(r"C:\Dev\anima-lora-trainer"))
}

#[cfg(not(debug_assertions))]
fn default_root() -> Option<PathBuf> {
    None
}
/// Consecutive failed starts before the app gives up and shows the error page.
pub(crate) const MAX_FAILED_STARTS: u32 = 3;
/// A start that stays healthy at least this long does not count towards
/// MAX_FAILED_STARTS (an occasional crash after real uptime is worth
/// respawning for, indefinitely).
pub(crate) const HEALTHY_ENOUGH: Duration = Duration::from_secs(30);
/// Cap for the one-time environment sync. A wedged network connection is
/// the only thing this catches; uv's own retries handle the rest.
pub(crate) const SYNC_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// How the runtime root (the Python project the backend + training run
/// from) was located. `Bundled` means the installer shipped the runtime as
/// resources and the shell owns a venv for it; every other source is a dev
/// checkout whose `.venv` plain `uv run` maintains.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RootSource {
    Env,
    Cwd,
    Bundled,
    Default,
}

/// The resolved runtime the backend runs from: root dir, uv executable,
/// whether the root is the installer's bundled copy (then the shell owns
/// the venv and syncs it before every start), and where that venv lives.
pub(crate) struct RuntimePlan {
    pub root: PathBuf,
    pub uv: PathBuf,
    pub bundled: bool,
    pub venv: Option<PathBuf>,
}

/// Pure half of the close gate: does any job snapshot report starting/running?
pub(crate) fn jobs_have_active(jobs: &[serde_json::Value]) -> bool {
    jobs.iter().any(|j| {
        j.get("status")
            .and_then(|s| s.as_str())
            .is_some_and(|s| s == "starting" || s == "running")
    })
}

/// What the health probe on port 10200 means for the close gate.
enum HealthState {
    /// Anima Studio answered with its service identity.
    Anima,
    /// Something is listening but did not answer in time: stay conservative.
    Timeout,
    /// Nothing is listening, or the answer is not Anima Studio.
    NotAnima,
}

fn health_service_state(client: &reqwest::blocking::Client) -> HealthState {
    let url = format!("http://{BACKEND_HOST}:{BACKEND_PORT}/api/health");
    let response = match client.get(&url).send() {
        Ok(response) => response,
        Err(e) if e.is_timeout() => return HealthState::Timeout,
        Err(_) => return HealthState::NotAnima,
    };
    let body = match response.text() {
        Ok(body) => body,
        Err(e) if e.is_timeout() => return HealthState::Timeout,
        Err(_) => return HealthState::NotAnima,
    };
    match serde_json::from_str::<serde_json::Value>(&body) {
        Ok(value) if health::has_anima_service(&value) => HealthState::Anima,
        _ => HealthState::NotAnima,
    }
}

fn active_jobs_via_jobs_route(client: &reqwest::blocking::Client) -> bool {
    let url = format!("http://{BACKEND_HOST}:{BACKEND_PORT}/api/jobs");
    let response = match client.get(&url).send() {
        Ok(response) => response,
        Err(e) if e.is_timeout() => {
            // The Anima backend is listening but too slow to answer: it may
            // well have a training job in flight. Stay conservative.
            return true;
        }
        Err(_) => return false,
    };
    let Ok(jobs) = response.json::<Vec<serde_json::Value>>() else {
        // Anima answered with an unexpected body: assume jobs may be running.
        return true;
    };
    jobs_have_active(&jobs)
}

/// True if the backend reports a job still starting/running. Jobs (downloads,
/// training, prep) outlive the window: closing it must not kill their process
/// tree, so while work is in flight the window minimizes instead of closing.
/// A foreign listener on port 10200 never blocks the close: only an Anima
/// Studio health identity leads to the jobs check (0.15).
pub(crate) fn has_active_jobs() -> bool {
    let Ok(client) = reqwest::blocking::Client::builder()
        .timeout(PROBE_TIMEOUT)
        .build()
    else {
        return false;
    };
    match health_service_state(&client) {
        HealthState::Anima => active_jobs_via_jobs_route(&client),
        HealthState::Timeout => true,
        HealthState::NotAnima => false,
    }
}

/// A usable runtime root: the training entry point plus the uv project
/// files the environment bootstrap syncs from.
fn is_runtime_root(path: &Path) -> bool {
    path.join("scripts/train.py").is_file()
        && path.join("pyproject.toml").is_file()
        && path.join("uv.lock").is_file()
}

/// True when both paths resolve to the same directory. Canonicalize handles
/// `\\?\` prefixes and case differences on Windows; fall back to a plain
/// comparison when either path cannot be resolved.
fn same_dir(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Resolution order: ANIMA_ROOT (dev override, taken as-is), CWD when it is
/// a runtime root and not itself one of the bundled candidates, the bundled
/// resources, then the debug-only machine default. Pure core so every branch
/// is testable without an AppHandle.
pub(crate) fn pick_root(
    env_root: Option<String>,
    cwd: &Path,
    candidates: &[PathBuf],
    default: Option<&Path>,
) -> Option<(PathBuf, RootSource)> {
    if let Some(root) = env_root {
        return Some((PathBuf::from(root), RootSource::Env));
    }
    // An installed app launched from its install dir has a CWD that is one
    // of the bundled candidates, so it must stay on the bundled path (venv
    // under app data). A release exe run from a checkout has a runtime-root
    // CWD that is not a candidate and keeps the dev-style .venv.
    let cwd_is_candidate = candidates.iter().any(|cand| same_dir(cwd, cand));
    if is_runtime_root(cwd) && !cwd_is_candidate {
        return Some((cwd.to_path_buf(), RootSource::Cwd));
    }
    for cand in candidates {
        if is_runtime_root(cand) {
            return Some((cand.clone(), RootSource::Bundled));
        }
    }
    if let Some(default) = default {
        if is_runtime_root(default) {
            return Some((default.to_path_buf(), RootSource::Default));
        }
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

pub(crate) fn runtime_root(app: &tauri::AppHandle) -> Option<(PathBuf, RootSource)> {
    pick_root(
        std::env::var("ANIMA_ROOT").ok(),
        &std::env::current_dir().unwrap_or_default(),
        &resource_candidates(app),
        default_root().as_deref(),
    )
}

/// The uv executable: PATH first, then the standard install locations - a
/// uv installed moments ago is not on this process's PATH yet, but the
/// error page's Retry should still find it without an app restart.
pub(crate) fn find_uv() -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
    if let Some(found) = find_uv_in(&dirs) {
        return Some(found);
    }
    std::env::var("USERPROFILE")
        .ok()
        .map(PathBuf::from)
        .and_then(|home| {
            find_uv_in(&[
                home.join(".local").join("bin"),
                home.join(".cargo").join("bin"),
            ])
        })
}

pub(crate) fn find_uv_in(dirs: &[PathBuf]) -> Option<PathBuf> {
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
pub(crate) fn app_data_dir(local_appdata: Option<String>) -> Option<PathBuf> {
    let base = local_appdata?;
    let mut dir = PathBuf::from(base);
    dir.push("Anima Studio");
    Some(dir)
}

/// The app's data root from the process environment; None when LOCALAPPDATA
/// cannot be resolved (callers surface an error page instead of guessing).
pub(crate) fn app_data() -> Option<PathBuf> {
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
pub(crate) fn resolve_dataset_dir(app_data: &Path) -> PathBuf {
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

/// sha256 hex digest of a file's bytes, streamed in chunks (the env sync
/// stamp must match the backend's hashlib-based comparison exactly).
pub(crate) fn file_sha256(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buf).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Some(hex::encode(hasher.finalize()))
}

/// Record the synced uv.lock identity in the venv so the backend's env
/// check can tell a current environment from a stale one. No stamp file
/// means a dev venv, which the backend checks by existence only.
pub(crate) fn write_sync_stamp(venv: &Path, lock: &Path) {
    if let Some(hash) = file_sha256(lock) {
        let _ = std::fs::write(venv.join(".anima-sync-stamp"), hash);
    }
}

pub(crate) fn backend_base() -> String {
    format!("http://{BACKEND_HOST}:{BACKEND_PORT}")
}

/// One log file per backend start, under the app's log dir
/// (%LOCALAPPDATA%\Anima Studio\logs). The supervisor must drain
/// the child's stdout/stderr anyway (an undrained pipe blocks the backend
/// once the OS buffer fills); the bytes are tee'd here so a crash leaves
/// evidence - without this the backend output is discarded and any
/// post-training death is undiagnosable.
pub(crate) fn open_backend_log(generation: u32) -> Option<std::fs::File> {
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
pub(crate) fn log_line(log: &mut Option<std::fs::File>, line: &str) {
    if let Some(file) = log {
        let _ = writeln!(file, "{line}");
    }
}

pub(crate) fn tee_event(ev: &CommandEvent, log: &mut Option<std::fs::File>) {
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

pub(crate) fn env_setup_log_path() -> Option<PathBuf> {
    app_log_dir().map(|dir| dir.join("env-setup.log"))
}

/// Last ~2 KiB of a file, for error pages (the full log stays on disk).
pub(crate) fn log_tail(path: &Path) -> String {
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

#[cfg(test)]
mod tests;
