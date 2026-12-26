use super::{
    app_data_dir, backend_url_uncached, default_root, file_sha256, find_uv_in,
    jobs_have_active, pick_root, resolve_dataset_dir, write_sync_stamp, RootSource,
    BACKEND_URL,
};
use std::path::PathBuf;

/// Fresh temp dir standing in for the app data dir; unique per test so
/// cargo's parallel test threads never share one.
fn temp_app_data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("anima-studio-cfg-{name}-{}", std::process::id()));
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
fn backend_url_uncached_adds_a_numeric_query() {
    let url = backend_url_uncached();
    assert!(url.starts_with(BACKEND_URL));
    let query = url[BACKEND_URL.len()..].strip_prefix("?v=").expect("query");
    assert!(!query.is_empty());
    assert!(query.chars().all(|c| c.is_ascii_digit()));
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

#[test]
fn config_with_schema_version_and_extra_keys_resolves_dataset_dir() {
    // The backend owns and versions config.json; the shell's read-only
    // resolver must ignore schema_version and keys it does not know.
    let app_data = temp_app_data("schema");
    let target = std::env::temp_dir().join("anima-studio-cfg-schema-target");
    let cfg = serde_json::json!({
        "schema_version": 1,
        "dataset_dir": target.to_str().expect("utf-8 path"),
        "legacy_key": {"enabled": true},
        "training": {"default_type": "character", "default_batch_size": 4},
        "ui": {"last_dataset": null, "last_page": null}
    });
    std::fs::write(app_data.join("config.json"), cfg.to_string()).expect("write config");
    assert_eq!(resolve_dataset_dir(&app_data), target);

    std::fs::write(
        app_data.join("config.json"),
        r#"{"schema_version": 1, "dataset_dir": "my-datasets", "extra": 1}"#,
    )
    .expect("write config");
    assert_eq!(resolve_dataset_dir(&app_data), app_data.join("my-datasets"));
    std::fs::remove_dir_all(&app_data).ok();
}

/// sha256("abc") - the canonical test vector; the stamp must match
/// the backend's hashlib comparison byte for byte.
const ABC_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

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
    let cwd = fake_runtime_root("root-env-cwd");
    let bundled = fake_runtime_root("root-env-bundled");
    let (root, source) = pick_root(
        Some(r"C:\elsewhere".to_string()),
        &cwd,
        &[bundled.clone()],
        Some(cwd.as_path()),
    )
    .expect("env root");
    assert_eq!(source, RootSource::Env);
    assert_eq!(root, PathBuf::from(r"C:\elsewhere"));
    for dir in [&cwd, &bundled] {
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn pick_root_prefers_bundled_when_cwd_is_the_install_dir() {
    // Installed app launched from its own directory: CWD is one of the
    // bundled candidates, so it must take the bundled path (venv under
    // app data), not the dev-style CWD branch.
    let install = fake_runtime_root("root-install");
    let (root, source) = pick_root(None, &install, &[install.clone()], None).expect("bundled root");
    assert_eq!(source, RootSource::Bundled);
    assert_eq!(root, install);
    std::fs::remove_dir_all(&install).ok();
}

#[test]
fn pick_root_uses_cwd_when_it_is_not_a_bundled_candidate() {
    // Release exe run from a checkout: the exe's copied resources are
    // candidates, but the runtime-root CWD is a different directory, so
    // the checkout keeps its own .venv (dev style).
    let checkout = fake_runtime_root("root-checkout");
    let resources = fake_runtime_root("root-resources");
    let (root, source) = pick_root(None, &checkout, &[resources.clone()], None).expect("cwd root");
    assert_eq!(source, RootSource::Cwd);
    assert_eq!(root, checkout);
    for dir in [&checkout, &resources] {
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn pick_root_uses_bundled_candidates_when_cwd_is_not_a_runtime_root() {
    let cwd = temp_app_data("root-plain-cwd");
    let bundled = fake_runtime_root("root-bundled");
    let (root, source) = pick_root(
        None,
        &cwd,
        &[PathBuf::from(r"C:\nope"), bundled.clone()],
        None,
    )
    .expect("bundled");
    assert_eq!(source, RootSource::Bundled);
    assert_eq!(root, bundled);
    for dir in [&cwd, &bundled] {
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn pick_root_default_fallback_is_debug_only() {
    // The build machine's checkout path is compiled in only for debug
    // builds; release builds have no default and must return None.
    assert_eq!(default_root().is_some(), cfg!(debug_assertions));
    let cwd = temp_app_data("root-default-cwd");
    assert!(pick_root(None, &cwd, &[], None).is_none());

    // An explicitly supplied default is still the last resort.
    let fallback = fake_runtime_root("root-default-fallback");
    let (root, source) =
        pick_root(None, &cwd, &[], Some(fallback.as_path())).expect("default root");
    assert_eq!(source, RootSource::Default);
    assert_eq!(root, fallback);
    for dir in [&cwd, &fallback] {
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn jobs_have_active_detects_starting_and_running() {
    let starting = serde_json::json!({"status": "starting"});
    let running = serde_json::json!({"status": "running"});
    let completed = serde_json::json!({"status": "completed"});
    let failed = serde_json::json!({"status": "failed"});
    let cancelled = serde_json::json!({"status": "cancelled"});
    let missing = serde_json::json!({"id": "no-status"});

    assert!(jobs_have_active(&[completed.clone(), running.clone()]));
    assert!(jobs_have_active(&[starting]));
    assert!(!jobs_have_active(&[completed, failed, cancelled, missing]));
    assert!(!jobs_have_active(&[]));
}

#[test]
fn find_uv_in_only_matches_uv_exe() {
    let dir = temp_app_data("uv-bin");
    assert_eq!(find_uv_in(&[dir.clone()]), None);
    std::fs::write(dir.join("uv.exe"), "").expect("fake uv");
    assert_eq!(find_uv_in(&[dir.clone()]), Some(dir.join("uv.exe")));
    std::fs::remove_dir_all(&dir).ok();
}
