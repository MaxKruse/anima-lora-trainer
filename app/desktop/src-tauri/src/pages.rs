//! In-webview status and error pages shown before the backend UI loads.

use std::path::Path;

use tauri::Manager;

use crate::health::AnimaIdentity;
use crate::runtime::backend_url_uncached;

pub(crate) fn navigate_to_app(app: &tauri::AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&format!(
            "window.location.href = '{}'",
            backend_url_uncached()
        ));
    }
}

/// Escapes text for interpolation into an HTML page.
fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn display_or(value: Option<&str>, fallback: &str) -> String {
    value
        .map(html_escape)
        .unwrap_or_else(|| fallback.to_string())
}

fn display_path(path: Option<&Path>) -> String {
    path.map(|path| html_escape(&path.display().to_string()))
        .unwrap_or_else(|| "not resolved".to_string())
}

/// Shared styling for the pre-backend status/error pages.
const PAGE_CSS: &str = r#"
html,body{height:100%;margin:0;background:#0d1117;color:#c9d1d9;font-family:system-ui,sans-serif}
body{display:flex;align-items:center;justify-content:center}
.box{max-width:640px;padding:24px;text-align:center;display:flex;flex-direction:column;gap:14px}
h1{margin:0;font-size:16px;color:#d29922}
pre{margin:0;white-space:pre-wrap;word-break:break-word;text-align:left;background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 12px;font-size:12px;color:#c9d1d9}
p{margin:0;color:#8b949e;font-size:12px;line-height:1.6}
.buttons{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
button{cursor:pointer;background:#238636;color:#fff;border:0;border-radius:6px;padding:8px 20px;font-size:14px}
button.secondary{background:#21262d;border:1px solid #30363d;color:#c9d1d9}
#diag-out{word-break:break-all}
"#;

const RETRY_ONCLICK: &str =
    "if(window.__TAURI__){window.__TAURI__.core.invoke('retry_backend').catch(function(e){alert(e)})}";

const DIAGNOSTICS_ONCLICK: &str = "if(window.__TAURI__){var b=this;b.disabled=true;b.textContent='Exporting...';window.__TAURI__.core.invoke('export_diagnostics').then(function(p){document.getElementById('diag-out').textContent='Diagnostics saved: '+p;b.disabled=false;b.textContent='Export diagnostics'}).catch(function(e){alert(String(e));b.disabled=false;b.textContent='Export diagnostics'})}";

/// Replaces the webview content with the given HTML.
fn eval_html(app: &tauri::AppHandle, html: &str) {
    let script = format!(
        "document.open();document.write({});document.close();",
        serde_json::to_string(html).unwrap_or_default()
    );
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&script);
    }
}

/// Replaces the webview content with a fatal-error page offering Retry.
pub(crate) fn show_backend_error(app: &tauri::AppHandle, message: &str) {
    let escaped = html_escape(message);
    let html = format!(
        r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>
html,body{{height:100%;margin:0;background:#0d1117;color:#c9d1d9;font-family:system-ui,sans-serif}}
body{{display:flex;align-items:center;justify-content:center}}
.box{{max-width:600px;padding:24px;text-align:center;display:flex;flex-direction:column;gap:14px}}
h1{{margin:0;font-size:16px;color:#f85149}}
pre{{margin:0;white-space:pre-wrap;text-align:left;background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 12px;font-size:12px;color:#8b949e}}
button{{cursor:pointer;background:#238636;color:#fff;border:0;border-radius:6px;padding:8px 20px;font-size:14px}}
.buttons{{display:flex;gap:10px;justify-content:center}}
p{{margin:0;color:#8b949e;font-size:12px}}
#diag-out{{word-break:break-all}}
</style></head><body><div class="box">
<h1>Anima Studio backend failed to start</h1>
<pre>{escaped}</pre>
<div class="buttons">
<button onclick="if(window.__TAURI__){{window.__TAURI__.core.invoke('retry_backend').catch(function(e){{alert(e)}})}}">Retry</button>
<button onclick="if(window.__TAURI__){{var b=this;b.disabled=true;b.textContent='Exporting…';window.__TAURI__.core.invoke('export_diagnostics').then(function(p){{document.getElementById('diag-out').textContent='Diagnostics saved: '+p;b.disabled=false;b.textContent='Export diagnostics'}}).catch(function(e){{alert(String(e));b.disabled=false;b.textContent='Export diagnostics'}})}}">Export diagnostics</button>
</div>
<p id="diag-out"></p>
<p>Check the logs under %LOCALAPPDATA%\Anima Studio\logs (backend-*.log, env-setup.log), then Retry. You can also quit from the tray icon and restart the app.</p>
</div></body></html>"#
    );
    eval_html(app, &html);
}

/// uv is a hard requirement - it owns the whole Python environment. A
/// dedicated page with install instructions instead of a generic backend
/// error: the fix is always "install uv", so say exactly that.
pub(crate) fn show_uv_missing_page(app: &tauri::AppHandle) {
    let html = r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>
html,body{height:100%;margin:0;background:#0d1117;color:#c9d1d9;font-family:system-ui,sans-serif}
body{display:flex;align-items:center;justify-content:center}
.box{max-width:640px;padding:24px;text-align:center;display:flex;flex-direction:column;gap:14px}
h1{margin:0;font-size:16px;color:#d29922}
p{margin:0;color:#8b949e;font-size:13px;line-height:1.6}
pre{margin:0;white-space:pre-wrap;text-align:left;background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 12px;font-size:12px;color:#c9d1d9}
button{cursor:pointer;background:#238636;color:#fff;border:0;border-radius:6px;padding:8px 20px;font-size:14px;align-self:center}
</style></head><body><div class="box">
<h1>uv is required</h1>
<p>Anima Studio uses <strong>uv</strong> (Astral's Python package manager) to set up and manage its Python environment, but it was not found on this system.</p>
<p>Install uv with either command below, then press Retry - or restart Anima Studio if the installer only updated your PATH:</p>
<pre>winget install --id=astral-sh.uv -e

powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"</pre>
<button onclick="if(window.__TAURI__){window.__TAURI__.core.invoke('retry_backend').catch(function(e){alert(e)})}">Retry</button>
<p>More options: https://docs.astral.sh/uv/getting-started/installation/</p>
</div></body></html>"#;
    eval_html(app, html);
}

/// First-launch environment bootstrap page. The venv sync downloads the
/// PyTorch/CUDA stack (several GB, once), so the status line tracks uv's
/// output live - a frozen-looking page for minutes reads as a hang.
pub(crate) fn show_setup_page(app: &tauri::AppHandle, _log_path: &std::path::Path) {
    let html = r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>
html,body{height:100%;margin:0;background:#0d1117;color:#c9d1d9;font-family:system-ui,sans-serif}
body{display:flex;align-items:center;justify-content:center}
.box{max-width:640px;padding:24px;text-align:center;display:flex;flex-direction:column;gap:14px;align-items:center}
h1{margin:0;font-size:16px}
.spin{width:28px;height:28px;border:3px solid #21262d;border-top-color:#58a6ff;border-radius:50%;animation:r 0.9s linear infinite}
@keyframes r{to{transform:rotate(1turn)}}
pre{margin:0;white-space:pre-wrap;text-align:left;width:100%;box-sizing:border-box;background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 12px;font-size:12px;color:#8b949e;min-height:3.5em}
p{margin:0;color:#8b949e;font-size:12px;line-height:1.6}
</style></head><body><div class="box">
<h1>Setting up the Python environment</h1>
<div class="spin"></div>
<pre id="setup-status">Starting uv sync…</pre>
<p>First launch only: uv installs the PyTorch/CUDA stack into a private environment
(about 3-4&nbsp;GB download, several GB on disk). Later launches start in seconds.</p>
</div>
<script>
window.__setSetupStatus = function (text) {
  var el = document.getElementById('setup-status');
  if (el) { el.textContent = text; }
};
</script>
</body></html>"#;
    eval_html(app, html);
}

/// Pushes a status line onto the setup page (no-op once the app has
/// navigated away from it).
pub(crate) fn eval_setup_status(app: &tauri::AppHandle, status: &str) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&format!(
            "window.__setSetupStatus && window.__setSetupStatus({});",
            serde_json::to_string(status).unwrap_or_default()
        ));
    }
}

/// Another Anima Studio backend holds the port with a different runtime root
/// or data dir: show both identities and never connect silently (0.15).
pub(crate) fn show_existing_backend_page(
    app: &tauri::AppHandle,
    identity: &AnimaIdentity,
    own_root: Option<&Path>,
    own_data: Option<&Path>,
) {
    eval_html(app, &existing_backend_html(identity, own_root, own_data));
}

/// A non-Anima process holds port 10200: say so with what answered (0.15).
pub(crate) fn show_port_conflict_page(app: &tauri::AppHandle, detail: &str) {
    eval_html(app, &port_conflict_html(detail));
}

fn existing_backend_html(
    identity: &AnimaIdentity,
    own_root: Option<&Path>,
    own_data: Option<&Path>,
) -> String {
    let running_root = display_or(identity.project_root.as_deref(), "not reported");
    let running_data = display_or(identity.data_dir.as_deref(), "not reported");
    let version = display_or(identity.version.as_deref(), "unknown");
    let pid = identity
        .pid
        .map(|pid| pid.to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let this_root = display_path(own_root);
    let this_data = display_path(own_data);
    format!(
        r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>{style}</style></head><body><div class="box">
<h1>Another Anima Studio backend is already running</h1>
<p>An Anima Studio backend is listening on port 10200, but it belongs to a different project folder or data folder than this window. This window did not connect to it, so your datasets and jobs stay separate.</p>
<pre>Running backend
  Project root: {running_root}
  Data dir:     {running_data}
  Version:      {version}
  PID:          {pid}

This window
  Runtime root: {this_root}
  App data dir: {this_data}</pre>
<p>Quit the other Anima Studio instance and press Retry, or start this window with the same folders. You can still use the existing backend; quitting this window will then leave it running.</p>
<div class="buttons">
<button onclick="{retry}">Retry</button>
<button class="secondary" onclick="window.location.href='{backend_url}'">Use existing backend</button>
</div>
</div></body></html>"#,
        style = PAGE_CSS,
        running_root = running_root,
        running_data = running_data,
        version = version,
        pid = pid,
        this_root = this_root,
        this_data = this_data,
        retry = RETRY_ONCLICK,
        backend_url = backend_url_uncached(),
    )
}

fn port_conflict_html(detail: &str) -> String {
    let detail = html_escape(detail);
    format!(
        r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Anima Studio</title>
<style>{style}</style></head><body><div class="box">
<h1>Port 10200 is in use by another program</h1>
<p>Another program is listening on port 10200, so this window will not start its own backend and will not connect to whatever answered.</p>
<pre>{detail}</pre>
<p>Close the program that owns port 10200 (for example a leftover server or another app), then press Retry.</p>
<div class="buttons">
<button onclick="{retry}">Retry</button>
<button class="secondary" onclick="{diagnostics}">Export diagnostics</button>
</div>
<p id="diag-out"></p>
</div></body></html>"#,
        style = PAGE_CSS,
        detail = detail,
        retry = RETRY_ONCLICK,
        diagnostics = DIAGNOSTICS_ONCLICK,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::BACKEND_URL;

    fn identity(root: &str, data: &str, version: &str, pid: u32) -> AnimaIdentity {
        AnimaIdentity {
            version: Some(version.into()),
            project_root: Some(root.into()),
            data_dir: Some(data.into()),
            pid: Some(pid),
        }
    }

    #[test]
    fn existing_backend_page_shows_running_identity_and_own_paths() {
        let html = existing_backend_html(
            &identity(r"C:\other\root", r"C:\other\data", "0.15.0", 4242),
            Some(Path::new(r"C:\this\root")),
            Some(Path::new(r"C:\this\data")),
        );

        assert!(html.contains(r"C:\other\root"));
        assert!(html.contains(r"C:\other\data"));
        assert!(html.contains("0.15.0"));
        assert!(html.contains("4242"));
        assert!(html.contains(r"C:\this\root"));
        assert!(html.contains(r"C:\this\data"));
        assert!(html.contains("Use existing backend"));
        assert!(html.contains("invoke('retry_backend')"));
        assert!(html.contains(BACKEND_URL));
        assert!(html.contains(&format!("{BACKEND_URL}?v=")));
    }

    #[test]
    fn existing_backend_page_reports_missing_identity_and_unresolved_own_paths() {
        let html = existing_backend_html(
            &AnimaIdentity {
                version: None,
                project_root: None,
                data_dir: None,
                pid: None,
            },
            None,
            None,
        );

        assert!(html.contains("not reported"), "{html}");
        assert!(html.contains("not resolved"), "{html}");
        assert!(html.contains("unknown"), "{html}");
    }

    #[test]
    fn existing_backend_page_escapes_dynamic_values() {
        let html = existing_backend_html(
            &identity(
                r"C:\<script>alert(1)</script>",
                r"C:\data\&quot;",
                "<b>0.15</b>",
                7,
            ),
            Some(Path::new(r"C:\<root>")),
            None,
        );

        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(!html.contains("<b>0.15</b>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("&lt;b&gt;0.15&lt;/b&gt;"));
        assert!(html.contains("&lt;root&gt;"));
        assert!(html.contains("&amp;quot;"));
    }

    #[test]
    fn port_conflict_page_shows_port_detail_and_actions() {
        let html = port_conflict_html("answered /api/health with HTTP 500: <html>boom</html>");

        assert!(html.contains("10200"));
        assert!(html.contains("answered /api/health with HTTP 500"));
        assert!(!html.contains("<html>boom</html>"));
        assert!(html.contains("&lt;html&gt;boom&lt;/html&gt;"));
        assert!(html.contains("invoke('retry_backend')"));
        assert!(html.contains("Export diagnostics"));
    }
}
