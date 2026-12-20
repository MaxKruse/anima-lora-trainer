"""Licensing invariants for the 1.0 release (0.14).

The installer bundles the license texts from licenses/. These tests keep
the copies in sync with their sources, keep tauri.conf.json and build.ps1
wired to the folder, and check the license facts in GET /api/about.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LICENSES = ROOT / "licenses"
LICENSE_FILES = (
    "ANIMA_STUDIO_LICENSE.txt",
    "SD_SCRIPTS_LICENSE.txt",
    "SIDECARS_LICENSE.txt",
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_license_files_exist():
    for name in LICENSE_FILES:
        assert (LICENSES / name).is_file(), f"missing licenses/{name}"


def test_anima_studio_license_copies_root_license():
    assert (LICENSES / "ANIMA_STUDIO_LICENSE.txt").read_bytes() == (
        ROOT / "LICENSE"
    ).read_bytes()


def test_sd_scripts_license_mentions_apache():
    text = _read(LICENSES / "SD_SCRIPTS_LICENSE.txt")
    assert "Apache License" in text
    assert "Version 2.0" in text


def test_sd_scripts_license_matches_submodule_when_checked_out():
    source = ROOT / "sd-scripts" / "LICENSE.md"
    if not source.is_file():
        pytest.skip("sd-scripts submodule not checked out (public clone)")
    assert (LICENSES / "SD_SCRIPTS_LICENSE.txt").read_bytes() == source.read_bytes()


def test_sidecars_license_states_mit_and_redistribution():
    text = _read(LICENSES / "SIDECARS_LICENSE.txt")
    lowered = text.lower()
    assert text.startswith("MIT License")
    assert "Permission is hereby granted, free of charge" in text
    assert "MaxKruse" in text
    for tool in ("rust34-downloader", "rust-image-resizer"):
        assert tool in text
    assert "tools/" in text
    assert "optional" in lowered
    assert "release build" in lowered
    assert "redistribut" in lowered


def test_licenses_readme_lists_each_file_and_optional_sidecars():
    candidates = [
        p for p in LICENSES.iterdir() if p.name.lower() in ("readme.md", "notice.md")
    ]
    assert candidates, "licenses/README.md or NOTICE.md is required"
    text = "\n".join(_read(p) for p in candidates)
    for name in LICENSE_FILES:
        assert name in text
    assert "optional" in text.lower()


def test_tauri_bundle_includes_licenses_folder():
    conf = json.loads(
        _read(ROOT / "app" / "desktop" / "src-tauri" / "tauri.conf.json")
    )
    assert conf["bundle"]["resources"]["../../../licenses"] == "licenses"


def _ps_array(name: str) -> set[str]:
    text = _read(ROOT / "app" / "desktop" / "build.ps1")
    match = re.search(r"\$" + re.escape(name) + r"\s*=\s*@\((.*?)\)", text, re.S)
    assert match, f"{name} not found in build.ps1"
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def test_build_preflight_requires_license_files():
    script = _read(ROOT / "app" / "desktop" / "build.ps1")
    required = _ps_array("requiredSources")
    for name in LICENSE_FILES:
        assert f"licenses\\{name}" in required
    assert "not required yet" not in script


def test_full_build_resource_preflight_requires_license_files():
    resources = _ps_array("resourceSources")
    for name in LICENSE_FILES:
        assert f"licenses\\{name}" in resources


def test_about_reports_license_facts():
    from app.backend import about

    about.reset_cache()
    try:
        body = about.about()
    finally:
        about.reset_cache()
    licenses = body["licenses"]
    assert licenses["app"] == "MIT"
    assert licenses["engine"] == "Apache-2.0"
    assert licenses["sidecars"] == "MIT"
    assert licenses["dir"] == str(ROOT / "licenses")
    for name in LICENSE_FILES:
        assert name in licenses["files"]
