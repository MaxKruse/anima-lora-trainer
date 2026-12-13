# Builds Anima Studio end to end:
#   1. web frontend (served by the backend)
#   2. Rust sidecar binaries -> app/bin/
#   3. Tauri desktop shell + NSIS installer (src-tauri/target/release/bundle/nsis/)
#
# Requirements: bun, cargo (rustup), uv, Windows with WebView2.
# Run from anywhere: powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")

Write-Host "== 1/4 web frontend"
Push-Location (Join-Path $root "app\web")
bun install
bun run build
Pop-Location

Write-Host "== 2/4 Rust sidecars -> app\bin"
New-Item -ItemType Directory -Force -Path (Join-Path $root "app\bin") | Out-Null
foreach ($tool in @("rust34-downloader", "rust-image-resizer")) {
    $src = Join-Path $root "tools\$tool"
    Push-Location $src
    Write-Host "  building $tool (release)"
    cargo build --release
    Copy-Item (Join-Path $src "target\release\$tool.exe") (Join-Path $root "app\bin\$tool.exe") -Force
    Pop-Location
}

Write-Host "== 3/4 bundled runtime sources"
# tauri.conf.json bundles these as installer resources (the installed app is
# self-contained: its own code + sidecars + frontend dist + the uv project
# files). A missing source ships a broken installer or fails opaquely, so
# check every resource source up front.
$resourceSources = @(
    "scripts\train.py",
    "sd-scripts\anima_train_network.py",
    "app\backend\main.py",
    "app\web\dist\index.html",
    "app\bin\rust34-downloader.exe",
    "app\bin\rust-image-resizer.exe",
    "pyproject.toml",
    "uv.lock"
)
foreach ($rel in $resourceSources) {
    if (-not (Test-Path (Join-Path $root $rel))) {
        throw "missing bundled-runtime source: $rel (app\web\dist and app\bin are build outputs of steps 1-2)"
    }
}

Write-Host "== 4/4 Tauri shell + NSIS installer"
Push-Location (Join-Path $root "app\desktop\src-tauri")
# Prefer a globally-installed `tauri` (bun install -g @tauri-apps/cli).
# `bunx @tauri-apps/cli` re-resolves with --no-cache --force and re-downloads
# the CLI every run; that fetch can hang indefinitely on a slow registry.
if (Get-Command tauri -ErrorAction SilentlyContinue) {
    tauri build
} else {
    bunx @tauri-apps/cli build
}
Pop-Location

$installer = Get-ChildItem (Join-Path $root "app\desktop\src-tauri\target\release\bundle\nsis\*.exe") |
    Where-Object { $_.Name -like "*setup*.exe" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host ""
Write-Host "Done. Installer: $($installer.FullName)"
