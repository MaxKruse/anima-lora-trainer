# Builds Anima Studio end to end:
#   0. preflight: required sources, frontend source, optional sidecars
#   1. web frontend (served by the backend)
#   2. Rust sidecar binaries -> app/bin/ (optional: private submodules under tools/)
#   3. bundled runtime resource preflight
#   4. Tauri desktop shell + NSIS installer (src-tauri/target/release/bundle/nsis/)
#
# Requirements: bun, Windows with WebView2, and cargo (rustup) only when
# sidecar sources are present. Without the optional tools/ submodules the
# build still succeeds; download/enhance are disabled in that build.
# Run from anywhere: powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1
# Preflight only (validates inputs, builds nothing, exits 0/1):
#   pwsh -File app/desktop/build.ps1 -PreflightOnly

param([switch]$PreflightOnly)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")

$requiredSources = @(
    "scripts\train.py",
    "sd-scripts\anima_train_network.py",
    "app\backend\main.py",
    "app\web\package.json",
    "app\web\src",
    "licenses\ANIMA_STUDIO_LICENSE.txt",
    "licenses\SD_SCRIPTS_LICENSE.txt",
    "licenses\SIDECARS_LICENSE.txt",
    "pyproject.toml",
    "uv.lock"
)

$sidecarTools = @(
    @{ Component = "download"; Tool = "rust34-downloader" },
    @{ Component = "enhance"; Tool = "rust-image-resizer" }
)

function Test-BuildPreflight {
    param([string]$Root)
    $failures = 0
    foreach ($rel in $requiredSources) {
        if (Test-Path (Join-Path $Root $rel)) {
            Write-Host "  [ok] required: $rel"
        } else {
            Write-Host "  [MISSING] required: $rel"
            $failures++
        }
    }

    $presentSidecars = 0
    foreach ($entry in $sidecarTools) {
        $cargoToml = Join-Path $Root "tools\$($entry.Tool)\Cargo.toml"
        if (Test-Path $cargoToml) {
            Write-Host "  [ok] sidecar source: tools\$($entry.Tool) (will be built and bundled)"
            $presentSidecars++
        } else {
            Write-Host "  [optional] sidecar source: tools\$($entry.Tool) absent - $($entry.Component) feature disabled in this build"
        }
    }

    if (Get-Command bun -ErrorAction SilentlyContinue) {
        Write-Host "  [ok] bun found"
    } else {
        Write-Host "  [MISSING] bun (frontend build)"
        $failures++
    }

    if ($presentSidecars -gt 0) {
        if (Get-Command cargo -ErrorAction SilentlyContinue) {
            Write-Host "  [ok] cargo found (needed for $presentSidecars sidecar source(s))"
        } else {
            Write-Host "  [MISSING] cargo (needed to build the present sidecar source(s))"
            $failures++
        }
    } else {
        Write-Host "  [optional] cargo not needed (no sidecar sources present)"
    }
    return $failures
}

function Write-PreflightSummary {
    param([int]$Failures)
    if ($Failures -gt 0) {
        Write-Host "Preflight FAILED: $Failures missing build input(s)."
    } else {
        Write-Host "Preflight passed: required build inputs present (sidecar sources are optional)."
    }
}

if ($PreflightOnly) {
    Write-Host "== Preflight (no build)"
    $failures = Test-BuildPreflight -Root $root
    Write-PreflightSummary -Failures $failures
    exit ([int]($failures -gt 0))
}

Write-Host "== 0/4 build preflight"
$failures = Test-BuildPreflight -Root $root
if ($failures -gt 0) {
    Write-PreflightSummary -Failures $failures
    exit 1
}
Write-Host "  missing sidecar sources above are optional: their features stay disabled in this build."

Write-Host "== 1/4 web frontend"
Push-Location (Join-Path $root "app\web")
bun install
bun run build
if ($LASTEXITCODE -ne 0) {
    throw "frontend build failed (exit code $LASTEXITCODE)"
}
Pop-Location

Write-Host "== 2/4 Rust sidecars -> app\bin (optional)"
$binDir = Join-Path $root "app\bin"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null
foreach ($entry in $sidecarTools) {
    $tool = $entry.Tool
    $src = Join-Path $root "tools\$tool"
    $bin = Join-Path $binDir "$tool.exe"
    if (-not (Test-Path (Join-Path $src "Cargo.toml"))) {
        Write-Warning "sidecar $tool sources absent (private submodule not checked out): the $($entry.Component) feature will be disabled in this build"
        if (Test-Path $bin) {
            Remove-Item $bin -Force
            Write-Host "  removed stale app\bin\$tool.exe so it is not bundled"
        }
        continue
    }
    Push-Location $src
    try {
        Write-Host "  building $tool (release)"
        cargo build --release
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed for $tool (exit code $LASTEXITCODE)"
        }
    } finally {
        Pop-Location
    }
    $exe = Join-Path $src "target\release\$tool.exe"
    if (-not (Test-Path $exe)) {
        throw "built sidecar missing: $exe"
    }
    Copy-Item $exe $bin -Force
}

Write-Host "== 3/4 bundled runtime sources"
# tauri.conf.json bundles these as installer resources (the installed app is
# self-contained: its own code + sidecars + frontend dist + the uv project
# files). Sidecar binaries are optional; the license texts are required; a
# missing required source ships a broken installer or fails opaquely, so
# check every required source up front.
$resourceSources = @(
    "scripts\train.py",
    "sd-scripts\anima_train_network.py",
    "app\backend\main.py",
    "app\web\dist\index.html",
    "licenses\ANIMA_STUDIO_LICENSE.txt",
    "licenses\SD_SCRIPTS_LICENSE.txt",
    "licenses\SIDECARS_LICENSE.txt",
    "pyproject.toml",
    "uv.lock"
)
foreach ($rel in $resourceSources) {
    if (-not (Test-Path (Join-Path $root $rel))) {
        throw "missing bundled-runtime source: $rel (app\web\dist is a build output of step 1)"
    }
}

Write-Host "== 4/4 Tauri shell + NSIS installer"
Push-Location (Join-Path $root "app\desktop\src-tauri")
try {
    # Prefer a globally-installed `tauri` (bun install -g @tauri-apps/cli).
    # `bunx @tauri-apps/cli` re-resolves with --no-cache --force and re-downloads
    # the CLI every run; that fetch can hang indefinitely on a slow registry.
    if (Get-Command tauri -ErrorAction SilentlyContinue) {
        tauri build
    } else {
        bunx @tauri-apps/cli build
    }
    if ($LASTEXITCODE -ne 0) {
        throw "tauri build failed (exit code $LASTEXITCODE)"
    }
} finally {
    Pop-Location
}

$installer = Get-ChildItem (Join-Path $root "app\desktop\src-tauri\target\release\bundle\nsis\*.exe") |
    Where-Object { $_.Name -like "*setup*.exe" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host ""
Write-Host "Done. Installer: $($installer.FullName)"
