# Release engineering (Anima Studio)

Anima Studio 1.0 targets Windows 10/11 x64 only (docs/adr/0005). CI and the
release workflow run on `windows-latest`; Linux and macOS are unsupported
for the app.

The frozen 1.0 contracts (data layout, schema versions, CLI flags, API) are
in [contracts.md](contracts.md); user-facing limits and the explicit
out-of-scope list are in [known-limitations.md](known-limitations.md).

## CI

`.github/workflows/ci.yml` runs on pull requests, pushes to `main`, and
manual `workflow_dispatch`. One job:

1. Checks out the repo without submodules and initializes only the public
   `sd-scripts` submodule. The private sidecar repos are never touched in
   CI; sidecars are optional components.
2. Sets up uv and bun and restores the uv, bun and Rust build caches. The
   Windows runner's preinstalled stable Rust toolchain is used directly.
3. Checks that the version files agree:
   `uv run --no-project python scripts/version.py check`.
4. Runs `uv sync --frozen`, `uvx ruff@0.17.8 check app/ scripts/`, and
   `uv run --no-sync python -m pytest -q`.
5. In `app/web`: `bun install --frozen-lockfile`, `bunx tsc --noEmit`,
   `bun run build`, `bun test ./src`.
6. In `app/desktop/src-tauri`: `cargo test`.
7. Runs `pwsh -File app/desktop/build.ps1 -PreflightOnly`, which validates
   the build inputs without building anything.

Every command is its own step under an explicit `pwsh` shell, so a failing
command fails the job instead of being masked by the last command's exit
code. New pushes cancel an in-progress run on the same ref so rapid pushes
do not burn a second Windows runner, and markdown-only changes skip CI to
avoid spending Windows minutes on documentation edits.

## Release workflow

`.github/workflows/release.yml` runs on any pushed tag matching `v*` (for
example `v1.0.0` or `v1.0.0-rc.1`) with `contents: write` permission.

Steps:

1. Checkout without submodules. The public `sd-scripts` submodule is always
   initialized. The private `tools/rust34-downloader` and
   `tools/rust-image-resizer` submodules are initialized only when the
   `SIDECARS_TOKEN` secret is set. Without the token the job logs a notice
   and builds without sidecars, so download and enhance stay disabled in
   that installer.
2. Runs `uv run --no-project python scripts/version.py check --expect $v`
   where `$v` is the tag with the leading `v` removed. A tag that does not
   match the three version files fails the workflow before building.
3. Runs `pwsh -File app/desktop/build.ps1`: full build (frontend, sidecars
   when present, Tauri shell, NSIS installer).
4. Optional signing: when both signing secrets are present, the PFX is
   decoded to a temp file, `app/desktop/sign.ps1` signs the installer, and
   an `always()` step removes the PFX file. When they are absent the
   workflow logs a notice and publishes an unsigned installer. Signing is
   not required for 1.0; users of an unsigned installer see the Windows
   SmartScreen warning (see [Signing](#signing)).
5. Locates exactly one `*setup*.exe` in
   `app/desktop/src-tauri/target/release/bundle/nsis/`; zero or several fail
   the workflow.
6. Writes `SHA256SUMS.txt` (lowercase SHA256, two spaces, installer file
   name) and `release-notes.md` (the CHANGELOG section for the version, via
   `scripts/version.py notes $v`).
7. Runs `gh release create` for the tag with the installer, `SHA256SUMS.txt`
   and `release-notes.md` as assets, `release-notes.md` as the release
   body, and the title `Anima Studio <version>`. A failing command fails the
   workflow.

## Secrets

Configure these under Settings > Secrets and variables > Actions in the
GitHub repository `MaxKruse/anima-lora-trainer`.

| Name | Kind | Required | Purpose |
| --- | --- | --- | --- |
| `SIDECARS_TOKEN` | secret | optional | PAT with read access to the private `MaxKruse/rust34-downloader` and `MaxKruse/rust-image-resizer` repos, used to check out the optional sidecar submodules for release builds. Without it, release installers omit the sidecars. |
| `WINDOWS_CERT_PFX_BASE64` | secret | optional | Base64 of the code-signing PFX certificate (with private key). When set with the password, the installer is signed; otherwise it is published unsigned. |
| `WINDOWS_CERT_PFX_PASSWORD` | secret | optional | Password of the PFX. |

`SIDECARS_TOKEN` should be a fine-grained PAT with Contents: Read-only on
the two private sidecar repositories. From a machine with `gh` logged in:

```powershell
# Fine-grained PAT for the two sidecar repos (prompts for the token)
gh secret set SIDECARS_TOKEN

# Optional code-signing certificate and password
[Convert]::ToBase64String([IO.File]::ReadAllBytes("cert.pfx")) |
    Set-Content "cert.pfx.base64" -Encoding ascii
Get-Content "cert.pfx.base64" -Raw | gh secret set WINDOWS_CERT_PFX_BASE64
Remove-Item "cert.pfx.base64"
gh secret set WINDOWS_CERT_PFX_PASSWORD
```

Delete the local `cert.pfx` copies and any base64 temp file when done. The
PFX and its password must never be committed to the repository.

## Signing

Signing is optional for 1.0. Unsigned installers are the default: Windows
SmartScreen shows "Windows protected your PC" until the user chooses
"More info" then "Run anyway". This is accepted for Anima Studio 1.0 and
no certificate is required to publish a release.

If both `WINDOWS_CERT_PFX_BASE64` and `WINDOWS_CERT_PFX_PASSWORD` are set
later, the release workflow signs the installer automatically with
Authenticode through `signtool` from the Windows SDK (Signing Tools):

- SHA256 file digest (`/fd SHA256`) and SHA256 timestamp digest
  (`/td SHA256`), with an RFC 3161 timestamp from
  `http://timestamp.digicert.com` (override with `-TimestampUrl`).
- `app/desktop/sign.ps1` looks for `signtool.exe` in PATH first and then
  uses the newest x64 SDK under
  `C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe`. It signs
  the installer with the PFX, verifies the result with
  `Get-AuthenticodeSignature` (the status must be `Valid`, otherwise it
  exits 1 with the status and signer details), and prints the signer
  subject and timestamp. The password is passed to signtool and is never
  echoed.
- Local signing:

  ```powershell
  pwsh -File app/desktop/sign.ps1 -Installer <setup.exe> -PfxPath <cert.pfx> -PfxPassword <password>
  ```

  Add `-TimestampUrl <url>` to use a different timestamp server.

Signing remains optional in the future. If a code-signing certificate is
procured later, add the two secrets and the next tag release will be
signed; SmartScreen still warns on new certificates until reputation
builds (EV certificates build reputation faster). Azure Trusted Signing is
a valid alternative to a PFX certificate, but this workflow implements the
PFX path. The timestamp keeps existing signatures verifiable after the
certificate expires.

## Version bumps and release notes

Three files carry the app version, and `tests/test_version_sync.py`
enforces that they agree:

- `app/desktop/src-tauri/Cargo.toml` (`[package] version`)
- `app/desktop/src-tauri/Cargo.lock` (only the `anima-studio` package)
- `app/desktop/src-tauri/tauri.conf.json` (top-level `version`; drives the
  installer filename and the uninstall entry)

`scripts/version.py` is stdlib only and runs without the project
environment:

```powershell
uv run --no-project python scripts/version.py check [--expect X.Y.Z]
uv run --no-project python scripts/version.py bump X.Y.Z
uv run --no-project python scripts/version.py notes X.Y.Z
```

- `check`: validates semver in all three files and fails on drift.
  `--expect` also requires the given version (a leading `v` is accepted, so
  a tag can be checked directly). CI runs `check`; the release workflow
  runs `check --expect <tag without v>`.
- `bump`: validates semver and atomically rewrites all three files (only
  the `anima-studio` entry in `Cargo.lock`), preserving formatting, and
  prints what changed.
- `notes`: prints the CHANGELOG section body for `## [X.Y.Z] - date`
  (without the heading or the link-reference footer). It fails when the
  section is missing or empty. The release workflow uses this as the
  release notes.

Release flow:

1. Add the `CHANGELOG.md` section `## [X.Y.Z] - YYYY-MM-DD` (Keep a
   Changelog style). Add its link reference to the footer if you maintain
   them.
2. Run `uv run --no-project python scripts/version.py bump X.Y.Z`.
3. Commit the three version files and `CHANGELOG.md` together on `main`.
4. Tag and push: `git tag vX.Y.Z`, then `git push origin vX.Y.Z`.
5. The tag push runs `.github/workflows/release.yml`. The release goes out
   with the installer, `SHA256SUMS.txt`, and `release-notes.md`.

Convention: semver, minor for features and patch for fixes. Prereleases
such as `1.0.0-rc.1` are valid versions and tags (`v1.0.0-rc.1`). Do not
move or reuse a tag after its release is published; bump instead.

## Local builds

```powershell
# Validate the build inputs only (exit 0 or 1, builds nothing)
pwsh -File app/desktop/build.ps1 -PreflightOnly

# Full build: frontend, optional sidecars, desktop shell, NSIS installer
powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1
```

The installer lands in `app/desktop/src-tauri/target/release/bundle/nsis/`
as `Anima Studio_<version>_x64-setup.exe`. A clean public clone builds
without the private `tools/` submodules; that build runs with dataset
download and the enhance prep stage disabled (the UI and API report the
missing sidecars). To include sidecars locally you need access to the
private repos:

```powershell
git submodule update --init tools/rust34-downloader tools/rust-image-resizer
```

Prerequisites: bun, Rust (cargo is needed only when sidecar sources are
present), uv, and the WebView2 runtime. `-PreflightOnly` reports missing
required files and tools (`bun`, and `cargo` when sidecars are present) and
exits 1 on failure; absent sidecar sources only warn.

## Verifying a download

`SHA256SUMS.txt` contains one line per release asset: the lowercase SHA256
hash, two spaces, then the published installer file name. The release
workflow replaces spaces with hyphens before uploading because GitHub
sanitizes spaces in asset names.

```powershell
$file = "Anima-Studio_1.0.0_x64-setup.exe"
(Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant()
Get-Content SHA256SUMS.txt
```

Compare the hash, or from Git Bash or WSL in the download folder run
`sha256sum -c SHA256SUMS.txt`. Optionally check the signature:

```powershell
(Get-AuthenticodeSignature -FilePath $file) | Format-List Status, SignerCertificate, TimeStamperCertificate
```

For a signed installer `Status` is `Valid`; `SignerCertificate.Subject` is
the publisher and `TimeStamperCertificate` is the timestamp. For the
default unsigned 1.0 installer `Status` is `NotSigned` and SmartScreen
shows the warning described above.

## Updates

There is no Tauri auto-updater for 1.0 (docs/adr/0005). Users update by
running the new installer, which installs in place and leaves the data
folders untouched. The GitHub release notes and the installer on the
release page are the update path.

## Release verification

Before publishing a release, run the ordered manual clean-machine
checklist in [release-checklist.md](release-checklist.md): artifact
hashes, SmartScreen behavior (including the expected unsigned warning), fresh
per-user install, first launch (uv/WebView2, env sync), setup checks,
model download, dataset import/prep, validation, a tiny GPU training
run, diagnostics export, update check, port 10200 conflict behavior,
uninstall leaving data, and the 0.10.0 -> 1.0.0 in-place upgrade. The
checklist also lists the automated tests that cover the non-manual parts.
