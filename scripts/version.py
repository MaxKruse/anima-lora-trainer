"""App version and release notes tooling for Anima Studio.

Stdlib only, so it runs without the project environment:
    uv run --no-project python scripts/version.py check [--expect VERSION]
    uv run --no-project python scripts/version.py bump VERSION
    uv run --no-project python scripts/version.py notes VERSION

The app version lives in three files that release CI keeps in sync:
app/desktop/src-tauri/Cargo.toml ([package] version),
app/desktop/src-tauri/Cargo.lock (only the anima-studio package) and
app/desktop/src-tauri/tauri.conf.json (top-level version).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAURI_DIR = Path("app") / "desktop" / "src-tauri"
FILES = ("Cargo.toml", "Cargo.lock", "tauri.conf.json")
SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_TOML_VERSION_RE = re.compile(
    r'(?m)^(?P<prefix>[ \t]*version[ \t]*=[ \t]*")(?P<value>[^"]*)(?P<suffix>")'
)
_PACKAGE_SECTION_RE = re.compile(r"(?ms)^\[package\][ \t]*\r?\n.*?(?=^\[|\Z)")
_LOCK_BLOCK_RE = re.compile(
    r"(?ms)^\[\[package\]\]\r?\n.*?(?=^\[|\Z)"
)
_JSON_VERSION_RE = re.compile(
    r'(?m)^(?P<prefix>[ \t]*"version"[ \t]*:[ \t]*")(?P<value>[^"]*)(?P<suffix>")'
)
_CHANGELOG_LINK_RE = re.compile(r"^\[[^\]]+\]:\s*\S+")


class VersionError(Exception):
    """A version file or changelog problem the CLI reports as an error."""


def _base(root: Path | None) -> Path:
    return ROOT if root is None else Path(root)


def _paths(base: Path) -> dict[str, Path]:
    tauri_dir = base / TAURI_DIR
    return {name: tauri_dir / name for name in FILES}


def _read(path: Path) -> str:
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            return handle.read()
    except OSError as exc:
        raise VersionError(f"cannot read {path}: {exc}") from exc


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _toml_version(block: str, label: str) -> str:
    match = _TOML_VERSION_RE.search(block)
    if match is None:
        raise VersionError(f"{label}: version line not found")
    return match.group("value")


def _package_section(text: str) -> re.Match:
    match = _PACKAGE_SECTION_RE.search(text)
    if match is None:
        raise VersionError("Cargo.toml: [package] section not found")
    return match


def _lock_anima_block(text: str) -> re.Match:
    for match in _LOCK_BLOCK_RE.finditer(text):
        if re.search(
            r'(?m)^name[ \t]*=[ \t]*"anima-studio"[ \t]*\r?$', match.group(0)
        ):
            return match
    raise VersionError('Cargo.lock: package "anima-studio" not found')


def _tauri_conf_version(text: str) -> str:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise VersionError(f"tauri.conf.json: invalid JSON ({exc})") from exc
    value = parsed.get("version") if isinstance(parsed, dict) else None
    if not isinstance(value, str):
        raise VersionError('tauri.conf.json: top-level "version" string not found')
    return value


def _read_version(label: str, text: str) -> str:
    if label == "Cargo.toml":
        return _toml_version(_package_section(text).group(0), label)
    if label == "Cargo.lock":
        return _toml_version(_lock_anima_block(text).group(0), label)
    return _tauri_conf_version(text)


def _replace_toml_version(block: str, version: str, label: str) -> str:
    updated, count = _TOML_VERSION_RE.subn(
        lambda match: match.group("prefix") + version + match.group("suffix"),
        block,
        count=1,
    )
    if count != 1:
        raise VersionError(f"{label}: version line not found")
    return updated


def _set_version(label: str, text: str, version: str) -> str:
    if label == "Cargo.toml":
        section = _package_section(text)
        start, end = section.span()
        block = _replace_toml_version(text[start:end], version, label)
        return text[:start] + block + text[end:]
    if label == "Cargo.lock":
        block_match = _lock_anima_block(text)
        start, end = block_match.span()
        block = _replace_toml_version(text[start:end], version, label)
        return text[:start] + block + text[end:]
    if not _JSON_VERSION_RE.search(text):
        raise VersionError('tauri.conf.json: top-level "version" key not found')
    updated, count = _JSON_VERSION_RE.subn(
        lambda match: match.group("prefix") + version + match.group("suffix"),
        text,
        count=1,
    )
    if count != 1 or _tauri_conf_version(updated) != version:
        raise VersionError('tauri.conf.json: could not update top-level "version"')
    return updated


def read_versions(root: Path | None = None) -> dict[str, str]:
    """Return the version from each app version file, keyed by file name."""
    base = _base(root)
    paths = _paths(base)
    return {label: _read_version(label, _read(path)) for label, path in paths.items()}


def check_versions(expect: str | None = None, root: Path | None = None) -> str:
    """Return the shared app version or raise VersionError on drift."""
    versions = read_versions(root)
    for label, value in versions.items():
        if not SEMVER_RE.fullmatch(value):
            raise VersionError(
                f"{label}: invalid version {value!r} "
                "(expected X.Y.Z with optional prerelease/build)"
            )
    if len(set(versions.values())) != 1:
        details = ", ".join(
            f"{label}={value}" for label, value in versions.items()
        )
        raise VersionError(f"version mismatch between files: {details}")
    version = versions["Cargo.toml"]
    if expect is not None:
        expected = expect.strip()
        if expected.startswith(("v", "V")):
            expected = expected[1:]
        if not SEMVER_RE.fullmatch(expected):
            raise VersionError(
                f"--expect {expect!r} is not a valid version "
                "(expected X.Y.Z with optional prerelease/build)"
            )
        if expected != version:
            raise VersionError(
                f"version mismatch: repository is {version}, expected {expected}"
            )
    return version


def bump_version(version: str, root: Path | None = None) -> list[tuple[str, str, str]]:
    """Set all three version files to *version*.

    Returns the (file name, old version, new version) changes; files
    already at the target version are left untouched.
    """
    if not isinstance(version, str) or not SEMVER_RE.fullmatch(version):
        raise VersionError(
            f"bump: invalid version {version!r} "
            "(expected X.Y.Z with optional prerelease/build)"
        )
    paths = _paths(_base(root))
    originals = {label: _read(path) for label, path in paths.items()}
    updates: dict[str, str] = {}
    changes: list[tuple[str, str, str]] = []
    for label, path in paths.items():
        old = _read_version(label, originals[label])
        updated = _set_version(label, originals[label], version)
        updates[label] = updated
        if updated != originals[label]:
            changes.append((label, old, version))
    for label, path in paths.items():
        if updates[label] != originals[label]:
            _atomic_write(path, updates[label])
    return changes


def changelog_notes(version: str, root: Path | None = None) -> str:
    """Return the CHANGELOG.md section for *version* (release notes body)."""
    path = _base(root) / "CHANGELOG.md"
    lines = _read(path).splitlines()
    heading = re.compile(r"^## \[" + re.escape(version) + r"\](?: - .*)?$")
    start = next(
        (index + 1 for index, line in enumerate(lines) if heading.match(line)),
        None,
    )
    if start is None:
        raise VersionError(
            f"CHANGELOG.md: no section for {version} "
            f"(expected a '## [{version}] - DATE' heading)"
        )
    collected: list[str] = []
    for line in lines[start:]:
        if line.startswith("## [") or _CHANGELOG_LINK_RE.match(line):
            break
        collected.append(line)
    notes = "\n".join(collected).strip()
    if not notes:
        raise VersionError(f"CHANGELOG.md: section for {version} is empty")
    return notes


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="version.py",
        description="Check, bump and extract release notes for the Anima Studio version.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser("check", help="verify the version files agree")
    check_parser.add_argument(
        "--expect",
        metavar="VERSION",
        help="also require this version (a leading v is ignored)",
    )
    bump_parser = commands.add_parser("bump", help="set all three version files")
    bump_parser.add_argument("version", metavar="VERSION")
    notes_parser = commands.add_parser("notes", help="print the CHANGELOG section")
    notes_parser.add_argument("version", metavar="VERSION")
    return parser


def _run(args: argparse.Namespace) -> int:
    if args.command == "check":
        version = check_versions(expect=args.expect)
        print(f"versions agree: {version}")
        return 0
    if args.command == "bump":
        changes = bump_version(args.version)
        if not changes:
            print(f"all files already at {args.version}")
        for label, old, new in changes:
            print(f"{label}: {old} -> {new}")
        return 0
    print(changelog_notes(args.version))
    return 0


def _configure_output() -> None:
    """Release notes may contain non-ASCII characters (for example arrows);
    always write UTF-8 instead of the Windows console code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    _configure_output()
    args = _build_parser().parse_args(argv)
    try:
        return _run(args)
    except VersionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
