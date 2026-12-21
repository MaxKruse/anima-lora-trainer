# ADR 0005 - Release scope and decisions

Date: 2026-12-20 - Status: accepted (milestone 0.14; installer signing note
updated 2026-12-21)

## Status

Accepted. Records the 1.0 answers to roadmap open decisions 1, 2, 3 and 7.

## Context

The 1.0 release has to be buildable from a public tag, legally
distributable, and supportable by one maintainer. Four open decisions from
the roadmap block that goal:

1. Whether 1.0 supports any platform besides Windows.
2. How the private `tools/` sidecar repositories are handled for CI, public
   clones and licensing.
3. Whether the app updates itself or tells the user about a new release.
4. Which contracts are frozen at 1.0 and how breaking changes are handled
   afterwards.

## Decision

### 1. Windows-only for 1.0

Anima Studio 1.0 supports Windows 10/11 x64 only. Linux and macOS are not
supported for the desktop app in 1.0. The CLI scripts may run on other
platforms, but that is unsupported for the app and not part of the 1.0
promise. Signing, path handling and the desktop E2E stay focused on one
platform.

### 2. Sidecars are optional components

The `tools/` repositories (`rust34-downloader`, `rust-image-resizer`) stay
private for 1.0. Both are first-party works of the project owner (MaxKruse)
and are redistributed under the MIT license when bundled in release builds;
`licenses/SIDECARS_LICENSE.txt` records that confirmation of redistribution
rights. Release builds include both binaries when their sources are present.
A clean public clone builds without them, and the dependent features disable
gracefully: `GET /api/capabilities` reports what is included, download and
the enhance prep stage answer 503 with actionable copy, and the UI disables
only those actions. Prep stages, validation and training work either way.

The app license (`licenses/ANIMA_STUDIO_LICENSE.txt`, MIT) and the
`sd-scripts` engine license (`licenses/SD_SCRIPTS_LICENSE.txt`, Apache-2.0)
are bundled next to the sidecar notice. `app/desktop/build.ps1` requires the
three texts before building, `tauri.conf.json` bundles `licenses/` into the
installer, and Settings > About shows the license identifiers and the
licenses folder.

### 3. Manual update notice, no auto-updater

The About panel checks the latest GitHub release of the public repo
(`MaxKruse/anima-lora-trainer`) through the GitHub releases API and shows an
"update available" notice with a link to the release page when a newer
version exists. The check is read-only and failure-tolerant (offline shows
nothing). There is no Tauri auto-updater for 1.0: it would need a committed
update signing key and release cadence. Users update by running the new
installer, which installs in place and leaves the data folders untouched.

### 4. App and CLI contracts frozen at 1.0

Both the app contracts and the CLI contract are frozen at 1.0:

- App: data layout and app data root, `config.json` schema, job artifact
  schema, backend API, preset format and `GET /api/about` fields.
- CLI and reproducibility: `scripts/train.py` flags and defaults,
  `training_config.json` (all effective parameters plus the exact
  `cli_command`), and `job_manifest.json`.

A breaking change to any of these requires a migration (schema version bump
with a migration function, or a deprecation window for CLI flags) and a
roadmap entry; existing data and saved commands must keep working or be
migrated automatically.

### 5. Installer signing is optional

Anima Studio 1.0 does not require Authenticode signing. Releases publish an
unsigned installer by default; users accept the Windows SmartScreen warning
("More info" -> "Run anyway") and no certificate is needed to publish.
The release workflow still signs automatically when both
`WINDOWS_CERT_PFX_BASE64` and `WINDOWS_CERT_PFX_PASSWORD` are configured,
so a certificate can be added later without app changes.

## Consequences

- Platform docs (README, app docs) state the Windows 10/11 x64 support scope;
  Linux/macOS builds are out of scope for 1.0.
- Contributors without access to the private `tools/` repos can build, run
  and test everything except download and enhance; release builds with the
  submodules bundle the sidecars and the MIT notice.
- The installer always carries the license texts and the app build fails
  early when one is missing.
- Update checks need no signing key or release infrastructure, and never
  modify an installation; release notes and the installer remain the update
  path.
- Release builds do not depend on a code-signing certificate; SmartScreen
  shows the expected warning for unsigned installers, and signing can be
  enabled by adding the optional PFX secrets.
- Future breaking changes cost a migration or deprecation window instead of
  being silent; tests pin the frozen shapes (`training_config.json`, config
  schema, About fields).
