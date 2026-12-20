//! Backend health identity: tells an adopted Anima Studio backend apart from
//! a foreign listener on port 10200 (0.15), and waits for the spawned child
//! to answer with its own identity.

use std::path::Path;
use std::time::Duration;

use serde_json::Value;
use tauri_plugin_shell::process::CommandEvent;

use crate::runtime::{backend_base, tee_event, BACKEND_PORT, PROBE_TIMEOUT};

/// Cap for a foreign response snippet shown on the port-conflict page.
const MAX_DETAIL_CHARS: usize = 200;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AnimaIdentity {
    pub version: Option<String>,
    pub project_root: Option<String>,
    pub data_dir: Option<String>,
    pub pid: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BackendProbe {
    Absent,
    Anima(AnimaIdentity),
    Foreign(String),
}

pub(crate) fn has_anima_service(value: &Value) -> bool {
    value.get("service").and_then(Value::as_str) == Some("anima-studio")
}

pub(crate) fn is_anima_health_json(value: &Value) -> bool {
    value.is_object() && has_anima_service(value)
}

fn string_field(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn identity_from_json(value: &Value) -> AnimaIdentity {
    AnimaIdentity {
        version: string_field(value, "version"),
        project_root: string_field(value, "project_root"),
        data_dir: string_field(value, "data_dir"),
        pid: value
            .get("pid")
            .and_then(Value::as_u64)
            .and_then(|pid| u32::try_from(pid).ok()),
    }
}

/// Single-line, length-capped body snippet for foreign-listener details.
fn body_snippet(body: &str) -> String {
    let collapsed = body.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut snippet: String = collapsed.chars().take(MAX_DETAIL_CHARS).collect();
    if collapsed.chars().count() > MAX_DETAIL_CHARS {
        snippet.push_str("...");
    }
    snippet
}

fn http_failure_detail(status: Option<u16>, body: &str) -> String {
    let label = status
        .map(|code| format!("HTTP {code}"))
        .unwrap_or_else(|| "an error status".to_string());
    let snippet = body_snippet(body);
    if snippet.is_empty() {
        format!("answered /api/health with {label} and an empty body")
    } else {
        format!("answered /api/health with {label}: {snippet}")
    }
}

pub(crate) fn classify_health_body(
    status_success: bool,
    body: &str,
    status: Option<u16>,
) -> BackendProbe {
    if !status_success {
        return BackendProbe::Foreign(http_failure_detail(status, body));
    }
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return BackendProbe::Foreign("answered /api/health with a non-JSON body".to_string());
    };
    if !is_anima_health_json(&value) {
        return BackendProbe::Foreign("answered /api/health but is not Anima Studio".to_string());
    }
    BackendProbe::Anima(identity_from_json(&value))
}

#[cfg(windows)]
fn normalize_for_compare(path: &Path) -> String {
    let text = path.to_string_lossy().replace('/', "\\");
    let trimmed = text.trim_end_matches('\\');
    let base = if trimmed.is_empty() {
        text.as_str()
    } else {
        trimmed
    };
    base.to_lowercase()
}

#[cfg(not(windows))]
fn normalize_for_compare(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    let trimmed = text.trim_end_matches('/');
    if trimmed.is_empty() {
        text.into_owned()
    } else {
        trimmed.to_string()
    }
}

fn paths_equivalent(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => normalize_for_compare(&ca) == normalize_for_compare(&cb),
        _ => normalize_for_compare(a) == normalize_for_compare(b),
    }
}

pub(crate) fn identity_matches(
    identity: &AnimaIdentity,
    own_root: Option<&Path>,
    own_data: Option<&Path>,
) -> bool {
    let (Some(own_root), Some(own_data)) = (own_root, own_data) else {
        return false;
    };
    let (Some(id_root), Some(id_data)) = (
        identity.project_root.as_deref(),
        identity.data_dir.as_deref(),
    ) else {
        return false;
    };
    paths_equivalent(Path::new(id_root), own_root) && paths_equivalent(Path::new(id_data), own_data)
}

/// Verify that a health response belongs to the backend this window spawned:
/// service identity plus the plan's runtime root, and the data dir when the
/// shell handed one over.
pub(crate) fn health_body_matches_backend(
    status_success: bool,
    body: &str,
    status: Option<u16>,
    own_root: &Path,
    own_data: Option<&Path>,
) -> bool {
    let BackendProbe::Anima(identity) = classify_health_body(status_success, body, status) else {
        return false;
    };
    let Some(id_root) = identity.project_root.as_deref() else {
        return false;
    };
    if !paths_equivalent(Path::new(id_root), own_root) {
        return false;
    }
    match (identity.data_dir.as_deref(), own_data) {
        (Some(id_data), Some(own_data)) => paths_equivalent(Path::new(id_data), own_data),
        (None, None) => true,
        _ => false,
    }
}

fn timeout_detail() -> String {
    format!(
        "something is listening on port {BACKEND_PORT} but did not answer /api/health within {}s",
        PROBE_TIMEOUT.as_secs()
    )
}

pub(crate) async fn probe_backend() -> BackendProbe {
    let Ok(client) = reqwest::Client::builder()
        .timeout(PROBE_TIMEOUT)
        .build()
    else {
        return BackendProbe::Foreign("could not create the health probe client".to_string());
    };
    let response = match client
        .get(format!("{}/api/health", backend_base()))
        .send()
        .await
    {
        Ok(response) => response,
        Err(e) if e.is_timeout() => return BackendProbe::Foreign(timeout_detail()),
        Err(_) => return BackendProbe::Absent,
    };
    let status = response.status();
    let body = match response.text().await {
        Ok(body) => body,
        Err(e) if e.is_timeout() => return BackendProbe::Foreign(timeout_detail()),
        Err(_) => String::new(),
    };
    classify_health_body(status.is_success(), &body, Some(status.as_u16()))
}

/// Polls /api/health after spawning the backend for up to ~60s while watching
/// the child's event stream. True once the backend answers with the identity
/// of the child we spawned (same runtime root and data dir); false if the
/// child exited first (channel closed) or the deadline passed. Checking the
/// identity here keeps a foreign listener that grabs the port after the
/// startup probe (for example while uv sync runs) from being adopted.
pub(crate) async fn wait_healthy(
    events: &mut tauri::async_runtime::Receiver<CommandEvent>,
    log: &mut Option<std::fs::File>,
    root: &Path,
    data: Option<&Path>,
) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    else {
        return false;
    };
    let url = format!("{}/api/health", backend_base());
    for _ in 0..120 {
        if let Ok(response) = client.get(&url).send().await {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            if health_body_matches_backend(
                status.is_success(),
                &body,
                Some(status.as_u16()),
                root,
                data,
            ) {
                return true;
            }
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

#[cfg(test)]
mod tests;
