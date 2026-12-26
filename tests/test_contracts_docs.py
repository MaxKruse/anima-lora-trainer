"""The frozen 1.0 documentation and contract cut.

Pins the schema_version constants of the frozen artifacts (config.json,
presets.json, job records, training_config.json, job_manifest.json), the
required statements in docs/contracts.md, docs/known-limitations.md and the
README, the API route inventory in the contract reference, and every
relative markdown link in the README and project docs.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

from app.backend import job_records, presets, settings
from scripts import train

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS = ROOT / "docs" / "contracts.md"
LIMITS = ROOT / "docs" / "known-limitations.md"
README = ROOT / "README.md"

FROZEN_VERSIONS = {
    "config.json": ("app.backend.settings.SCHEMA_VERSION", settings.SCHEMA_VERSION),
    "presets.json": ("app.backend.presets.SCHEMA_VERSION", presets.SCHEMA_VERSION),
    "Job record": ("app.backend.job_records.SCHEMA_VERSION", job_records.SCHEMA_VERSION),
    "training_config.json": (
        "scripts.train.TRAINING_CONFIG_SCHEMA_VERSION",
        train.TRAINING_CONFIG_SCHEMA_VERSION,
    ),
    "job_manifest.json": (
        "scripts.train.JOB_MANIFEST_SCHEMA_VERSION",
        train.JOB_MANIFEST_SCHEMA_VERSION,
    ),
}

FROZEN_ITEMS = (
    "app data layout",
    "config.json",
    "presets.json",
    "training_config.json",
    "job_manifest.json",
    "cli flags",
    "job artifacts",
    "validation marker",
    "trash",
)


def test_frozen_schema_version_constants_match_contracts_doc():
    text = CONTRACTS.read_text(encoding="utf-8")
    for label, (symbol, value) in FROZEN_VERSIONS.items():
        assert value == 1, f"{label}: schema_version must be 1"
        rows = [
            line
            for line in text.splitlines()
            if label in line and symbol in line and "schema_version: 1" in line
        ]
        assert rows, f"{label} / {symbol} row with schema_version: 1 missing"
        assert f"`{symbol}`" in text, f"{symbol} is not documented"


def test_contracts_doc_covers_every_frozen_item():
    text = CONTRACTS.read_text(encoding="utf-8").lower()
    for item in FROZEN_ITEMS:
        assert item in text, f"docs/contracts.md does not mention {item!r}"


def test_contracts_doc_lists_every_api_route():
    text = CONTRACTS.read_text(encoding="utf-8")
    inventory_section = text.split("API route inventory", 1)[1].split(
        "Key cross-cutting contracts", 1
    )[0]
    documented = set(
        re.findall(
            r"`(GET|POST|PUT|DELETE) (/api/[^`?\s]+)",
            inventory_section,
        )
    )
    inventory = (ROOT / "tests" / "test_api_route_coverage.py").read_text(
        encoding="utf-8"
    )
    expected = set(
        re.findall(r'\("(GET|POST|PUT|DELETE)", "(/api/[^"]+)"\):', inventory)
    )
    assert len(expected) == 39
    assert documented == expected


def test_known_limitations_has_the_1_0_limits():
    text = LIMITS.read_text(encoding="utf-8").lower()
    for phrase in (
        "windows 10/11 x64 only",
        "nvidia gpu is required",
        "not bundled",
        "one gpu and one job at a time",
        "no training resume from checkpoints",
        "no image generation",
        "no captioning or model merging",
        "no telemetry or crash upload",
        "localhost-only",
        "longpathsenabled",
        "there is no in-app auto-updater",
        "out of scope for 1.0",
    ):
        assert phrase in text, f"docs/known-limitations.md is missing {phrase!r}"
    for link in ("contracts.md", "release-checklist.md"):
        assert f"({link})" in LIMITS.read_text(encoding="utf-8")


def test_readme_is_user_facing_and_links_the_docs():
    text = README.read_text(encoding="utf-8")
    for heading in ("## Requirements", "## Install", "## First run", "## Getting help"):
        assert heading in text, f"README is missing {heading!r}"
    for stale in (
        "## Project Structure",
        "## Output Structure",
        "## Implementation Notes",
        "## Default Parameters",
        "## CLI Reference",
    ):
        assert stale not in text, f"README still has a {stale!r} section"
    for target in (
        "README_SCRIPTS.md",
        "docs/known-limitations.md",
        "docs/contracts.md",
        "docs/release-checklist.md",
        "docs/release.md",
        "AGENTS.md",
    ):
        assert f"({target})" in text, f"README does not link {target}"


_FENCED = re.compile(r"(?ms)^\s*(```|~~~).*?^\s*\1\s*$")
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]*)\)")
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _markdown_links(text: str) -> list[str]:
    """Relative link targets outside code blocks and inline code."""
    text = _FENCED.sub("", text)
    text = _INLINE_CODE.sub("", text)
    targets = []
    for raw in _LINK.findall(text):
        target = raw.strip()
        if target.startswith("<"):
            end = target.find(">")
            if end == -1:
                continue
            target = target[1:end]
        else:
            target = target.split()[0] if target else ""
        if not target or target.startswith("#") or _SCHEME.match(target):
            continue
        targets.append(unquote(target.split("#", 1)[0]))
    return targets


def _markdown_files() -> list[Path]:
    files = [
        ROOT / "README.md",
        ROOT / "README_SCRIPTS.md",
        ROOT / "AGENTS.md",
        ROOT / "app" / "AGENTS.md",
    ]
    files += sorted((ROOT / "docs").glob("*.md"))
    files += sorted((ROOT / "docs" / "adr").glob("*.md"))
    files += sorted((ROOT / "app" / "docs").glob("*.md"))
    return files


def test_relative_markdown_links_resolve():
    problems: list[str] = []
    for md_file in _markdown_files():
        for target in _markdown_links(md_file.read_text(encoding="utf-8")):
            base = ROOT if target.startswith("/") else md_file.parent
            resolved = base / target.lstrip("/")
            if not resolved.exists():
                problems.append(
                    f"{md_file.relative_to(ROOT).as_posix()}: {target} -> {resolved}"
                )
    assert not problems, "\n".join(problems)
