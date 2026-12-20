//! In-webview status and error pages shown before the backend UI loads.

use tauri::Manager;

use crate::runtime::BACKEND_URL;

pub(crate) fn navigate_to_app(app: &tauri::AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval(&format!("window.location.href = '{BACKEND_URL}'"));
    }
}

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
    let escaped = message
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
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
