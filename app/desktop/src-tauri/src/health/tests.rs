use super::*;
use std::path::PathBuf;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("anima-health-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn identity(root: &str, data: &str) -> AnimaIdentity {
    AnimaIdentity {
        version: Some("0.15.0".into()),
        project_root: Some(root.into()),
        data_dir: Some(data.into()),
        pid: Some(4242),
    }
}

#[test]
fn classify_health_body_parses_anima_identity() {
    let body = r#"{
        "ok": true,
        "service": "anima-studio",
        "version": "0.15.0",
        "pid": 1234,
        "project_root": "C:\\Dev\\anima-lora-trainer",
        "data_dir": "C:\\Users\\test\\AppData\\Local\\Anima Studio",
        "datasets_dir": "C:\\data\\datasets",
        "jobs_dir": "C:\\data\\jobs"
    }"#;

    match classify_health_body(true, body, Some(200)) {
        BackendProbe::Anima(identity) => {
            assert_eq!(identity.version.as_deref(), Some("0.15.0"));
            assert_eq!(identity.pid, Some(1234));
            assert_eq!(
                identity.project_root.as_deref(),
                Some(r"C:\Dev\anima-lora-trainer")
            );
            assert_eq!(
                identity.data_dir.as_deref(),
                Some(r"C:\Users\test\AppData\Local\Anima Studio")
            );
        }
        other => panic!("expected Anima, got {other:?}"),
    }
}

#[test]
fn classify_health_body_tolerates_missing_optional_fields() {
    let body = r#"{"ok": true, "service": "anima-studio"}"#;

    match classify_health_body(true, body, Some(200)) {
        BackendProbe::Anima(identity) => {
            assert_eq!(identity.version, None);
            assert_eq!(identity.project_root, None);
            assert_eq!(identity.data_dir, None);
            assert_eq!(identity.pid, None);
        }
        other => panic!("expected Anima, got {other:?}"),
    }
}

#[test]
fn classify_health_body_rejects_wrong_service() {
    let body = r#"{"ok": true, "service": "something-else"}"#;

    match classify_health_body(true, body, Some(200)) {
        BackendProbe::Foreign(detail) => {
            assert!(detail.contains("not Anima Studio"), "{detail}");
        }
        other => panic!("expected Foreign, got {other:?}"),
    }
}

#[test]
fn classify_health_body_rejects_non_json() {
    match classify_health_body(true, "<html>hello</html>", Some(200)) {
        BackendProbe::Foreign(detail) => {
            assert!(detail.contains("non-JSON"), "{detail}");
        }
        other => panic!("expected Foreign, got {other:?}"),
    }
}

#[test]
fn classify_health_body_reports_http_failure_with_status_and_snippet() {
    match classify_health_body(false, "  <h1>boom</h1>  ", Some(503)) {
        BackendProbe::Foreign(detail) => {
            assert!(detail.contains("HTTP 503"), "{detail}");
            assert!(detail.contains("<h1>boom</h1>"), "{detail}");
        }
        other => panic!("expected Foreign, got {other:?}"),
    }
}

#[test]
fn classify_health_body_handles_empty_failure_body() {
    match classify_health_body(false, "   ", Some(500)) {
        BackendProbe::Foreign(detail) => {
            assert!(detail.contains("HTTP 500"), "{detail}");
            assert!(detail.contains("empty body"), "{detail}");
        }
        other => panic!("expected Foreign, got {other:?}"),
    }
}

#[test]
fn classify_health_body_truncates_long_bodies_by_character() {
    let body = "é".repeat(5000);

    match classify_health_body(false, &body, Some(500)) {
        BackendProbe::Foreign(detail) => {
            assert!(detail.ends_with("..."), "{detail}");
            assert!(
                detail.chars().count() < 400,
                "{} chars",
                detail.chars().count()
            );
        }
        other => panic!("expected Foreign, got {other:?}"),
    }
}

#[test]
fn anima_health_json_requires_the_anima_service() {
    assert!(is_anima_health_json(
        &serde_json::json!({"ok": true, "service": "anima-studio"})
    ));
    assert!(has_anima_service(
        &serde_json::json!({"service": "anima-studio"})
    ));
    assert!(!is_anima_health_json(
        &serde_json::json!({"ok": true, "service": "other"})
    ));
    assert!(!has_anima_service(&serde_json::json!({"ok": true})));
    assert!(!is_anima_health_json(&serde_json::json!(["anima-studio"])));
}

#[test]
fn identity_matches_only_same_root_and_data() {
    let own_root = temp_dir("own-root");
    let own_data = temp_dir("own-data");
    let other_root = temp_dir("other-root");
    let other_data = temp_dir("other-data");
    let root = own_root.to_string_lossy().into_owned();
    let data = own_data.to_string_lossy().into_owned();

    assert!(identity_matches(
        &identity(&root, &data),
        Some(&own_root),
        Some(&own_data)
    ));
    assert!(!identity_matches(
        &identity(&other_root.to_string_lossy(), &data),
        Some(&own_root),
        Some(&own_data)
    ));
    assert!(!identity_matches(
        &identity(&root, &other_data.to_string_lossy()),
        Some(&own_root),
        Some(&own_data)
    ));

    for dir in [&own_root, &own_data, &other_root, &other_data] {
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn identity_matches_requires_both_sides_present() {
    let own_root = temp_dir("missing-root");
    let own_data = temp_dir("missing-data");
    let root = own_root.to_string_lossy().into_owned();
    let data = own_data.to_string_lossy().into_owned();
    let mut id = identity(&root, &data);

    assert!(identity_matches(&id, Some(&own_root), Some(&own_data)));
    assert!(!identity_matches(&id, None, Some(&own_data)));
    assert!(!identity_matches(&id, Some(&own_root), None));
    id.project_root = None;
    assert!(!identity_matches(&id, Some(&own_root), Some(&own_data)));
    id = identity(&root, &data);
    id.data_dir = None;
    assert!(!identity_matches(&id, Some(&own_root), Some(&own_data)));

    for dir in [&own_root, &own_data] {
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn health_body_matches_backend_requires_service_and_own_root() {
    let own_root = temp_dir("spawn-root");
    let own_data = temp_dir("spawn-data");
    let root = own_root.to_string_lossy().into_owned();
    let data = own_data.to_string_lossy().into_owned();
    let body = serde_json::json!({
        "ok": true,
        "service": "anima-studio",
        "project_root": root,
        "data_dir": data
    })
    .to_string();

    assert!(health_body_matches_backend(
        true,
        &body,
        Some(200),
        &own_root,
        Some(&own_data)
    ));
    assert!(!health_body_matches_backend(
        true,
        &body,
        Some(200),
        &own_data,
        Some(&own_data)
    ));
    assert!(!health_body_matches_backend(
        true,
        &body,
        Some(200),
        &own_root,
        Some(&own_data.join("other"))
    ));
    assert!(!health_body_matches_backend(
        true,
        r#"{"ok": true}"#,
        Some(200),
        &own_root,
        Some(&own_data)
    ));
    assert!(!health_body_matches_backend(
        false,
        &body,
        Some(500),
        &own_root,
        Some(&own_data)
    ));

    // Without a handed-over data dir, the child reports none.
    let no_data = serde_json::json!({
        "ok": true,
        "service": "anima-studio",
        "project_root": root
    })
    .to_string();
    assert!(health_body_matches_backend(
        true,
        &no_data,
        Some(200),
        &own_root,
        None
    ));
    // A backend that reported a data dir does not match a window without one.
    assert!(!health_body_matches_backend(
        true,
        &body,
        Some(200),
        &own_root,
        None
    ));
    // A missing runtime root is never our spawned child.
    let no_root = serde_json::json!({
        "ok": true,
        "service": "anima-studio",
        "data_dir": data
    })
    .to_string();
    assert!(!health_body_matches_backend(
        true,
        &no_root,
        Some(200),
        &own_root,
        Some(&own_data)
    ));

    for dir in [&own_root, &own_data] {
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn identity_matches_normalizes_separators_and_trailing_slashes() {
    // Nonexistent paths take the normalization branch (no canonicalize).
    let id = identity(r"C:/Users/test/Anima Studio/", "C:/Users/test/Data/");
    assert!(identity_matches(
        &id,
        Some(Path::new(r"C:\Users\test\Anima Studio")),
        Some(Path::new(r"C:\Users\test\Data"))
    ));
}

#[cfg(windows)]
#[test]
fn identity_matches_ignores_windows_case() {
    let id = identity(r"c:\users\test\anima studio", r"C:\USERS\TEST\DATA\");
    assert!(identity_matches(
        &id,
        Some(Path::new(r"C:\Users\test\Anima Studio\")),
        Some(Path::new(r"c:\users\test\data"))
    ));
}
