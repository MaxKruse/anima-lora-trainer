# Builds Anima Studio end to end:
#   1. web frontend (served by the backend)
#   2. Rust sidecar binaries -> app/bin/
#   3. Tauri desktop shell + NSIS installer (src-tauri/target/release/bundle/nsis/)
#
# Requirements: bun, cargo (rustup), uv, Windows with WebView2.
# Run from anywhere: powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")

Write-Host "== 1/3 web frontend"
Push-Location (Join-Path $root "app\web")
bun install
bun run build
Pop-Location

Write-Host "== 2/3 Rust sidecars -> app\bin"
New-Item -ItemType Directory -Force -Path (Join-Path $root "app\bin") | Out-Null
foreach ($tool in @("rust34-downloader", "rust-image-resizer")) {
    $src = Join-Path $root "tools\$tool"
    Push-Location $src
    Write-Host "  building $tool (release)"
    cargo build --release
    Copy-Item (Join-Path $src "target\release\$tool.exe") (Join-Path $root "app\bin\$tool.exe") -Force
    Pop-Location
}

Write-Host "== 3/3 Tauri shell + NSIS installer"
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
