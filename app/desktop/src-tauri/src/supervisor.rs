//! Backend child supervision: spawn, health wait, respawn and env sync.

use std::io::{BufRead, Read, Write};
use std::process::{Command as StdCommand, Stdio};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::Manager;
use tauri_plugin_shell::process::CommandEvent;
use tauri_plugin_shell::ShellExt;

use crate::pages::{
    eval_setup_status, navigate_to_app, show_backend_error, show_setup_page,
    show_uv_missing_page,
};
use crate::runtime::{
    app_data, backend_base, env_setup_log_path, find_uv, log_line, log_tail, open_backend_log,
    probe_backend, resolve_dataset_dir, runtime_root, tee_event, write_sync_stamp, RootSource,
    RuntimePlan, BACKEND_PORT, HEALTHY_ENOUGH, MAX_FAILED_STARTS, SYNC_TIMEOUT,
};
use crate::state::{Backend, FORCE_QUIT, GENERATION, SHUTTING_DOWN, SYNC_CHILD};

/// Kills the child we spawned, if any. `mark` records the teardown as
/// intentional so the supervisor does not respawn it (tray Quit / app exit);
/// with `mark: false` it only clears a hung child out of the way.
/// taskkill /F /T takes the whole tree: a plain kill would orphan the Python
/// process holding the port (uv spawns Python as a child of its own).
pub(crate) fn teardown_child(app: &tauri::AppHandle, mark: bool) {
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
pub(crate) fn kill_sync_child() {
    if let Some(pid) = SYNC_CHILD.lock().expect("sync lock").take() {
        let _ = StdCommand::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .status();
    }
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
        // Record the synced lock identity so the backend's env check can
        // tell a current venv from a stale one (docs/adr/0001).
        if let Some(venv) = &plan.venv {
            write_sync_stamp(venv, &plan.root.join("uv.lock"));
        }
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
    // repo's datasets/ when the variable is absent. ANIMA_DATA_DIR lets
    // the backend resolve the models directory itself (settings first,
    // then <data>\models - the shell must NOT pin ANIMA_MODELS_DIR, or a
    // settings change would need a restart; docs/adr/0001/0003).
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
    if let Some(dir) = app_data() {
        command = command.env("ANIMA_DATA_DIR", dir);
    }
    command = command.env("ANIMA_APP_VERSION", env!("CARGO_PKG_VERSION"));
    let (events, child) = command
        .spawn()
        .map_err(|e| format!("failed to start backend: {e}"))?;
    *app.state::<Backend>().child.lock().expect("backend lock") = Some(child);
    Ok(events)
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
pub(crate) fn start(app: tauri::AppHandle) {
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    SHUTTING_DOWN.store(false, Ordering::SeqCst);
    app.state::<Backend>().failed_starts.store(0, Ordering::SeqCst);
    teardown_child(&app, false);
    kill_sync_child();
    tauri::async_runtime::spawn(async move {
        start_flow(app, generation).await;
    });
}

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
