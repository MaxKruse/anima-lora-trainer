//! Process-wide supervisor state shared by the shell modules.

use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::Mutex;

use tauri_plugin_shell::process::CommandChild;

/// Set only by the tray "Quit" item: the ExitRequested handler must not
/// prevent this one.
pub static FORCE_QUIT: AtomicBool = AtomicBool::new(false);

/// Set when teardown_child() removes a child we spawned, so the supervisor
/// can tell an intentional shutdown from a crash.
pub static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

/// The environment-sync child (bundled installs only), recorded so an app
/// quit mid-setup cannot orphan it: RunEvent::Exit taskkills it.
pub static SYNC_CHILD: Mutex<Option<u32>> = Mutex::new(None);

/// Bumped whenever a fresh backend generation replaces the previous one
/// (retry). A supervisor whose generation went stale stops respawning, so
/// two supervisors can never fight over the child slot.
pub static GENERATION: AtomicU32 = AtomicU32::new(0);

pub struct Backend {
    pub child: Mutex<Option<CommandChild>>,
    /// Consecutive starts that did not stay healthy for HEALTHY_ENOUGH.
    pub failed_starts: AtomicU32,
}
