# Licenses and notices

These files are bundled into the Anima Studio installer as the `licenses/`
resource and summarized in the app's Settings > About section.

| File | Covers | License |
|---|---|---|
| `ANIMA_STUDIO_LICENSE.txt` | Anima Studio (desktop app, backend, web UI) and the Python scripts in this repo; exact copy of the root `LICENSE` | MIT, LoRA Matrix Trainer contributors |
| `SD_SCRIPTS_LICENSE.txt` | The `sd-scripts/` submodule (kohya-ss/sd-scripts training engine); exact copy of `sd-scripts/LICENSE.md` | Apache License 2.0 |
| `SIDECARS_LICENSE.txt` | The optional sidecar binaries `rust34-downloader` and `rust-image-resizer`, built from the private `tools/` submodules | MIT, MaxKruse |

`ANIMA_STUDIO_LICENSE.txt` and `SD_SCRIPTS_LICENSE.txt` are exact copies of
their source licenses; `tests/test_licensing.py` fails if they drift.

The sidecar binaries are optional components. A public clone without the
private `tools/` submodules builds and runs without them: dataset download
and the enhance prep stage stay disabled, and the rest of the app works.
When their sources are available, release builds bundle both binaries and
`SIDECARS_LICENSE.txt` confirms their redistribution under the MIT license.
