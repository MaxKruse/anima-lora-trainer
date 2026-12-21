use std::process::Command;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Windows creation flags for console children spawned by the GUI shell.
pub(crate) const fn hidden_creation_flags() -> u32 {
    #[cfg(windows)]
    {
        CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Prevent a console window from flashing when the shell spawns console
/// children (uv sync, diagnostics export, taskkill).
pub(crate) fn hide_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(hidden_creation_flags());
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;

    #[test]
    fn hidden_creation_flags_disable_the_console_window_on_windows() {
        if cfg!(windows) {
            assert_eq!(hidden_creation_flags(), 0x0800_0000);
        }
    }

    #[test]
    fn hidden_console_commands_still_run_and_capture_output() {
        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("cmd");
            command.args(["/C", "echo", "ok"]);
            command
        };
        #[cfg(not(windows))]
        let mut command = {
            let mut command = Command::new("sh");
            command.args(["-c", "echo ok"]);
            command
        };
        hide_console(&mut command);
        command.stdout(Stdio::piped());
        let output = command.output().expect("hidden command should run");
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "ok");
    }
}
