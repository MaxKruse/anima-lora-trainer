"""Version and changelog tooling invariants for releases (0.14).

scripts/version.py keeps the three app version files in sync and feeds
GitHub release notes from CHANGELOG.md. These tests pin the behavior the
CI and release workflows rely on.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import version

ROOT = Path(__file__).resolve().parent.parent
TAURI_DIR = Path("app") / "desktop" / "src-tauri"
FILES = ("Cargo.toml", "Cargo.lock", "tauri.conf.json")

SYNTHETIC_CHANGELOG = """# Changelog

## [Unreleased]

## [1.0.0] - 2026-12-20

### Added

- First release.

## [0.9.0] - 2026-11-01

Old notes.

[Unreleased]: https://example.test/compare/v0.9.0...HEAD
[1.0.0]: https://example.test/compare/v0.9.0...v1.0.0
[0.9.0]: https://example.test/releases/tag/v0.9.0
"""


def _copy_repo_root(tmp_path: Path) -> Path:
    for name in FILES:
        target = tmp_path / TAURI_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / TAURI_DIR / name, target)
    shutil.copyfile(ROOT / "CHANGELOG.md", tmp_path / "CHANGELOG.md")
    return tmp_path


def _write_minimal(root: Path, app_version: str) -> None:
    """A tiny three-file repo; another package deliberately shares the
    app version so tests can prove only the anima-studio entry changes."""
    tauri_dir = root / TAURI_DIR
    tauri_dir.mkdir(parents=True, exist_ok=True)
    (tauri_dir / "Cargo.toml").write_text(
        f'[package]\nname = "anima-studio"\nversion = "{app_version}"\n\n'
        '[dependencies]\nserde = "1"\n',
        encoding="utf-8",
    )
    (tauri_dir / "Cargo.lock").write_text(
        "version = 4\n\n"
        '[[package]]\nname = "anima-studio"\n'
        f'version = "{app_version}"\n'
        'dependencies = [\n "serde",\n]\n\n'
        '[[package]]\nname = "serde"\n'
        f'version = "{app_version}"\n',
        encoding="utf-8",
    )
    (tauri_dir / "tauri.conf.json").write_text(
        '{\n  "productName": "Anima Studio",\n'
        f'  "version": "{app_version}",\n'
        '  "identifier": "xyz.mkruse.anima-studio"\n}\n',
        encoding="utf-8",
    )


def _set_cargo_toml_version(text: str, new: str) -> str:
    lines = text.splitlines(keepends=True)
    in_package = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("["):
            in_package = stripped == "[package]"
        elif in_package and stripped.startswith("version"):
            lines[index] = re.sub(r'"[^"]*"', f'"{new}"', line, count=1)
            return "".join(lines)
    raise AssertionError("Cargo.toml version line not found")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _copy_repo_root(tmp_path)


def test_repo_version_files_agree():
    versions = version.read_versions()
    assert set(versions) == set(FILES)
    current = versions["Cargo.toml"]
    assert all(value == current for value in versions.values())
    assert version.SEMVER_RE.fullmatch(current)
    assert version.check_versions() == current


def test_current_app_version_has_changelog_heading():
    current = version.read_versions()["tauri.conf.json"]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{current}]" in changelog


def test_check_expect_accepts_tag_prefix():
    current = version.read_versions()["Cargo.toml"]
    assert version.check_versions(expect=current) == current
    assert version.check_versions(expect=f"v{current}") == current


def test_check_expect_rejects_other_version():
    with pytest.raises(version.VersionError) as excinfo:
        version.check_versions(expect="99.0.0")
    message = str(excinfo.value)
    assert "99.0.0" in message
    assert version.read_versions()["Cargo.toml"] in message


def test_check_rejects_mismatched_files(repo: Path):
    conf_path = repo / TAURI_DIR / "tauri.conf.json"
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    conf["version"] = "9.9.9"
    conf_path.write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(version.VersionError) as excinfo:
        version.check_versions(root=repo)
    message = str(excinfo.value)
    assert "tauri.conf.json" in message
    assert "9.9.9" in message


def test_check_rejects_invalid_version(repo: Path):
    toml_path = repo / TAURI_DIR / "Cargo.toml"
    text = toml_path.read_text(encoding="utf-8")
    toml_path.write_text(_set_cargo_toml_version(text, "1.0"), encoding="utf-8")
    with pytest.raises(version.VersionError) as excinfo:
        version.check_versions(root=repo)
    message = str(excinfo.value)
    assert "Cargo.toml" in message
    assert "1.0" in message


def test_check_reports_missing_package_in_lock(repo: Path):
    lock_path = repo / TAURI_DIR / "Cargo.lock"
    lock_path.write_text(
        'version = 4\n\n[[package]]\nname = "other"\nversion = "0.13.0"\n',
        encoding="utf-8",
    )
    with pytest.raises(version.VersionError) as excinfo:
        version.check_versions(root=repo)
    message = str(excinfo.value)
    assert "Cargo.lock" in message
    assert "anima-studio" in message


class TestSemverRegex:
    @pytest.mark.parametrize(
        "value",
        [
            "0.13.0",
            "1.0.0",
            "1.0.0-rc.1",
            "1.0.0+build.5",
            "2.0.0-beta.2+exp.sha.5114f85",
        ],
    )
    def test_accepts_valid_versions(self, value):
        assert version.SEMVER_RE.fullmatch(value)

    @pytest.mark.parametrize(
        "value",
        ["1.0", "1.0.0.0", "v1.0.0", "01.2.3", "1.0.0-", "", "1.0.0 "],
    )
    def test_rejects_invalid_versions(self, value):
        assert not version.SEMVER_RE.fullmatch(value)


def test_bump_updates_all_three_files(repo: Path):
    old = version.read_versions(root=repo)["Cargo.toml"]
    result = version.bump_version("1.0.0-rc.1", root=repo)
    assert version.read_versions(root=repo) == {
        name: "1.0.0-rc.1" for name in FILES
    }
    assert version.check_versions(root=repo) == "1.0.0-rc.1"
    assert set(result) == {("Cargo.toml", old, "1.0.0-rc.1"), ("Cargo.lock", old, "1.0.0-rc.1"), ("tauri.conf.json", old, "1.0.0-rc.1")}


def test_bump_preserves_other_content(repo: Path):
    before = {
        name: (repo / TAURI_DIR / name).read_text(encoding="utf-8") for name in FILES
    }
    old = version.read_versions(root=repo)["Cargo.toml"]
    version.bump_version("2.3.4", root=repo)
    after = {
        name: (repo / TAURI_DIR / name).read_text(encoding="utf-8") for name in FILES
    }
    assert after["Cargo.toml"] == before["Cargo.toml"].replace(
        f'version = "{old}"', 'version = "2.3.4"', 1
    )
    assert after["tauri.conf.json"] == before["tauri.conf.json"].replace(
        f'"version": "{old}"', '"version": "2.3.4"', 1
    )
    conf = json.loads(after["tauri.conf.json"])
    assert conf["productName"] == "Anima Studio"
    assert conf["identifier"] == "xyz.mkruse.anima-studio"


def test_bump_leaves_other_lock_packages_untouched(repo: Path):
    lock_path = repo / TAURI_DIR / "Cargo.lock"
    before = lock_path.read_text(encoding="utf-8")
    old = version.read_versions(root=repo)["Cargo.lock"]
    version.bump_version("2.3.4", root=repo)
    after = lock_path.read_text(encoding="utf-8")
    before_blocks = before.split("[[package]]")
    after_blocks = after.split("[[package]]")
    assert len(before_blocks) == len(after_blocks)
    changed = [
        index
        for index, (old_block, new_block) in enumerate(zip(before_blocks, after_blocks))
        if old_block != new_block
    ]
    assert len(changed) == 1
    index = changed[0]
    assert 'name = "anima-studio"' in before_blocks[index]
    assert after_blocks[index] == before_blocks[index].replace(
        f'version = "{old}"', 'version = "2.3.4"', 1
    )


def test_bump_only_touches_anima_studio_when_versions_collide(tmp_path: Path):
    _write_minimal(tmp_path, "0.13.0")
    version.bump_version("0.14.0", root=tmp_path)
    lock_text = (tmp_path / TAURI_DIR / "Cargo.lock").read_text(encoding="utf-8")
    assert lock_text.count('version = "0.14.0"') == 1
    assert lock_text.count('version = "0.13.0"') == 1
    blocks = lock_text.split("[[package]]")
    anima = [block for block in blocks if 'name = "anima-studio"' in block]
    serde = [block for block in blocks if 'name = "serde"' in block]
    assert 'version = "0.14.0"' in anima[0]
    assert 'version = "0.13.0"' in serde[0]


def test_bump_rejects_invalid_version(repo: Path):
    before = {
        name: (repo / TAURI_DIR / name).read_text(encoding="utf-8") for name in FILES
    }
    for bad in ("1.0", "v1.0.0", "1.0.0.0", "01.0.0", "1.0.0-"):
        with pytest.raises(version.VersionError):
            version.bump_version(bad, root=repo)
    for name in FILES:
        assert (
            repo / TAURI_DIR / name
        ).read_text(encoding="utf-8") == before[name]


def test_bump_leaves_no_temp_files(repo: Path):
    version.bump_version("2.0.0", root=repo)
    leftovers = sorted(
        path.name for path in (repo / TAURI_DIR).iterdir() if path.name not in FILES
    )
    assert leftovers == []


def test_bump_is_a_noop_at_the_same_version(repo: Path):
    current = version.read_versions(root=repo)["Cargo.toml"]
    assert version.bump_version(current, root=repo) == []
    assert version.read_versions(root=repo)["Cargo.toml"] == current


def test_notes_returns_section_without_heading_or_footer(tmp_path: Path):
    (tmp_path / "CHANGELOG.md").write_text(SYNTHETIC_CHANGELOG, encoding="utf-8")
    notes = version.changelog_notes("1.0.0", root=tmp_path)
    assert notes.startswith("### Added")
    assert notes.endswith("- First release.")
    assert "## [1.0.0]" not in notes
    assert "## [0.9.0]" not in notes
    assert "example.test" not in notes


def test_notes_stops_at_link_footer_for_oldest_section(tmp_path: Path):
    (tmp_path / "CHANGELOG.md").write_text(SYNTHETIC_CHANGELOG, encoding="utf-8")
    assert version.changelog_notes("0.9.0", root=tmp_path) == "Old notes."


def test_notes_accepts_prerelease_version(tmp_path: Path):
    text = SYNTHETIC_CHANGELOG.replace(
        "## [1.0.0] - 2026-12-20", "## [1.0.0-rc.1] - 2026-12-01"
    )
    (tmp_path / "CHANGELOG.md").write_text(text, encoding="utf-8")
    notes = version.changelog_notes("1.0.0-rc.1", root=tmp_path)
    assert notes.startswith("### Added")
    assert "example.test" not in notes


def test_notes_missing_section_fails(tmp_path: Path):
    (tmp_path / "CHANGELOG.md").write_text(SYNTHETIC_CHANGELOG, encoding="utf-8")
    with pytest.raises(version.VersionError) as excinfo:
        version.changelog_notes("2.0.0", root=tmp_path)
    assert "2.0.0" in str(excinfo.value)


def test_notes_current_version_has_content():
    current = version.read_versions()["Cargo.toml"]
    notes = version.changelog_notes(current)
    assert notes
    assert not notes.startswith("## [")


def test_notes_empty_section_fails(tmp_path: Path):
    text = SYNTHETIC_CHANGELOG.replace(
        "### Added\n\n- First release.\n\n", ""
    )
    (tmp_path / "CHANGELOG.md").write_text(text, encoding="utf-8")
    with pytest.raises(version.VersionError) as excinfo:
        version.changelog_notes("1.0.0", root=tmp_path)
    assert "1.0.0" in str(excinfo.value)


def test_cli_check_ok(capsys):
    current = version.read_versions()["Cargo.toml"]
    assert version.main(["check", "--expect", current]) == 0
    assert current in capsys.readouterr().out


def test_cli_check_failure_exits_nonzero(capsys):
    assert version.main(["check", "--expect", "9.9.9"]) == 1
    captured = capsys.readouterr()
    assert "9.9.9" in captured.err


def test_cli_bump_and_notes_on_temp_repo(tmp_path: Path, monkeypatch, capsys):
    _write_minimal(tmp_path, "0.13.0")
    (tmp_path / "CHANGELOG.md").write_text(SYNTHETIC_CHANGELOG, encoding="utf-8")
    monkeypatch.setattr(version, "ROOT", tmp_path)
    assert version.main(["bump", "1.0.0"]) == 0
    output = capsys.readouterr().out
    assert "1.0.0" in output
    assert version.read_versions(root=tmp_path) == {
        name: "1.0.0" for name in FILES
    }
    assert version.main(["notes", "1.0.0"]) == 0
    assert "First release." in capsys.readouterr().out


def test_cli_notes_prints_non_ascii_on_cp1252_stdout(tmp_path: Path):
    _write_minimal(tmp_path, "1.0.0")
    (tmp_path / "CHANGELOG.md").write_text(
        "## [1.0.0] - 2026-12-20\n\n- Arrow \u2192 and umlaut \u00e4.\n",
        encoding="utf-8",
    )
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
        "import version\n"
        f"version.ROOT = Path({str(tmp_path)!r})\n"
        "raise SystemExit(version.main(['notes', '1.0.0']))\n"
    )
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert "Arrow \u2192" in result.stdout.decode("utf-8")


def test_cli_notes_missing_section_exits_nonzero(tmp_path: Path, monkeypatch, capsys):
    _write_minimal(tmp_path, "1.0.0")
    (tmp_path / "CHANGELOG.md").write_text(SYNTHETIC_CHANGELOG, encoding="utf-8")
    monkeypatch.setattr(version, "ROOT", tmp_path)
    assert version.main(["notes", "3.0.0"]) == 1
    captured = capsys.readouterr()
    assert "3.0.0" in captured.err
    assert captured.out == ""
