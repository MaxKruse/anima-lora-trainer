//! Runtime location, app paths, logging and health checks for the supervisor.

use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use tauri::Manager;
use tauri_plugin_shell::process::CommandEvent;

pub(crate) const BACKEND_HOST: &str = "127.0.0.1";
pub(crate) const BACKEND_PORT: u16 = 10200;
pub(crate) const BACKEND_URL: &str = "http://127.0.0.1:10200/";
/// Last-resort runtime root for dev machines that keep the repo at the
/// historical location. Installed builds never reach it: the installer
/// bundles the runtime as resources (see tauri.conf.json).
const DEFAULT_REPO: &str = r"C:\Dev\anima-lora-trainer";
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

/// True if the backend reports a job still starting/running. Jobs (downloads,
/// training, prep) outlive the window: closing it must not kill their process
/// tree, so while work is in flight the window minimizes instead of closing.
pub(crate) fn has_active_jobs() -> bool {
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
pub(crate) fn pick_root(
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

pub(crate) fn runtime_root(app: &tauri::AppHandle) -> Option<(PathBuf, RootSource)> {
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
            find_uv_in(&[home.join(".local").join("bin"), home.join(".cargo").join("bin")])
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

pub(crate) async fn probe_backend() -> bool {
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
mod tests {
    use super::{
        app_data_dir, file_sha256, find_uv_in, pick_root, resolve_dataset_dir,
        write_sync_stamp, RootSource,
    };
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

    /// sha256("abc") - the canonical test vector; the stamp must match
    /// the backend's hashlib comparison byte for byte.
    const ABC_SHA256: &str =
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn file_sha256_matches_the_known_digest() {
        let dir = temp_app_data("sha");
        let file = dir.join("data.bin");
        std::fs::write(&file, b"abc").expect("write file");
        assert_eq!(file_sha256(&file).as_deref(), Some(ABC_SHA256));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn write_sync_stamp_records_the_lock_hash() {
        let dir = temp_app_data("stamp");
        let venv = dir.join("venv");
        std::fs::create_dir_all(&venv).expect("create venv");
        let lock = dir.join("uv.lock");
        std::fs::write(&lock, b"abc").expect("write lock");
        write_sync_stamp(&venv, &lock);
        assert_eq!(
            std::fs::read_to_string(venv.join(".anima-sync-stamp")).expect("read stamp"),
            ABC_SHA256
        );
        std::fs::remove_dir_all(&dir).ok();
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
