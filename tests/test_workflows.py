"""CI and release workflow invariants (0.14).

The workflows are YAML, so parse them and assert the contract the
release-engineering milestone promises: what CI runs, which secrets the
release workflow needs, and how it optionally signs and publishes an installer.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"
RELEASE = ROOT / ".github" / "workflows" / "release.yml"
SIGN_SCRIPT = ROOT / "app" / "desktop" / "sign.ps1"


def _load(path: Path) -> dict:
    assert path.is_file(), f"missing workflow: {path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _trigger(workflow: dict):
    # PyYAML resolves the unquoted YAML 1.1 key `on` to boolean True.
    return workflow.get("on", workflow.get(True))


def _job(workflow: dict) -> dict:
    jobs = workflow["jobs"]
    assert len(jobs) == 1, "expected exactly one job"
    return next(iter(jobs.values()))


def _steps(workflow: dict) -> list[dict]:
    return _job(workflow)["steps"]


def _run_text(workflow: dict) -> str:
    return "\n".join(str(step.get("run", "")) for step in _steps(workflow))


def _step_with(workflow: dict, needle: str) -> dict:
    matches = [step for step in _steps(workflow) if needle in str(step.get("run", ""))]
    assert matches, f"no step run contains {needle!r}"
    return matches[0]


def _uses(workflow: dict) -> list[str]:
    return [str(step["uses"]) for step in _steps(workflow) if "uses" in step]


def _checkout_step(workflow: dict) -> dict:
    matches = [
        step for step in _steps(workflow) if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert matches, "no checkout step"
    return matches[0]


def _job_shell(workflow: dict) -> str:
    return _job(workflow).get("defaults", {}).get("run", {}).get("shell", "")


def test_ci_triggers():
    triggers = _trigger(_load(CI))
    assert "pull_request" in triggers
    assert "push" in triggers
    assert "main" in triggers["push"]["branches"]
    assert "workflow_dispatch" in triggers


def test_ci_runs_on_windows_with_timeout():
    job = _job(_load(CI))
    assert job["runs-on"] == "windows-latest"
    assert isinstance(job["timeout-minutes"], int)
    assert 60 <= job["timeout-minutes"] <= 90
    assert not job.get("strategy", {}).get("matrix")


def test_ci_checks_out_without_submodules():
    with_config = _checkout_step(_load(CI)).get("with", {})
    assert str(with_config.get("submodules", "")).lower() == "false"


def test_ci_inits_only_public_submodule():
    run_text = _run_text(_load(CI))
    assert "git submodule update --init sd-scripts" in run_text
    private_tools = ("tools/rust34-downloader", "tools/rust-image-resizer")
    for tool in private_tools:
        assert tool not in run_text, f"CI must not touch private submodule {tool}"
    assert "SIDECARS_TOKEN" not in run_text


def test_ci_sets_up_toolchains_and_caches():
    workflow = _load(CI)
    uses = _uses(workflow)
    assert any(use.startswith("astral-sh/setup-uv@") for use in uses)
    assert any(use.startswith("oven-sh/setup-bun@") for use in uses)
    # windows-latest already ships stable Rust; reuse it instead of paying
    # for a toolchain install on every run.
    assert "dtolnay/rust-toolchain@stable" not in uses
    assert any(use.startswith("Swatinem/rust-cache@") for use in uses)
    cache_step = next(
        step for step in _steps(workflow) if str(step.get("uses", "")).startswith("Swatinem/rust-cache@")
    )
    workspaces = str(cache_step.get("with", {}).get("workspaces", ""))
    assert "app/desktop/src-tauri" in workspaces


def test_ci_cancels_superseded_runs_and_skips_docs_only_changes():
    workflow = _load(CI)
    concurrency = workflow["concurrency"]
    assert concurrency["cancel-in-progress"] is True
    assert "github.ref" in concurrency["group"]
    triggers = _trigger(workflow)
    assert "**/*.md" in triggers["push"]["paths-ignore"]
    assert "**/*.md" in triggers["pull_request"]["paths-ignore"]


def test_ci_runs_required_commands():
    workflow = _load(CI)
    run_text = _run_text(workflow)
    for command in (
        "git submodule update --init sd-scripts",
        "uv sync --frozen",
        "uvx ruff@0.17.8 check app/ scripts/",
        "uv run --no-sync python -m pytest -q",
        "bun install --frozen-lockfile",
        "bunx tsc --noEmit",
        "bun run build",
        "bun test ./src",
        "cargo test",
    ):
        assert command in run_text, f"CI is missing {command!r}"
    assert "scripts/version.py check" in run_text
    preflight = _step_with(workflow, "build.ps1")
    assert "-PreflightOnly" in str(preflight["run"])
    assert "pwsh" in str(preflight["run"]).lower()


def test_ci_command_working_directories():
    workflow = _load(CI)
    assert _step_with(workflow, "bunx tsc --noEmit")["working-directory"] == "app/web"
    assert _step_with(workflow, "bun test ./src")["working-directory"] == "app/web"
    assert _step_with(workflow, "cargo test")["working-directory"] == "app/desktop/src-tauri"


def test_ci_uses_powershell_and_checks_each_command():
    workflow = _load(CI)
    assert _job_shell(workflow).lower() == "pwsh"
    raw = CI.read_text(encoding="utf-8")
    assert "/bin/bash" not in raw
    # Frontend commands run as separate steps so a mid-block failure fails
    # the job instead of being masked by the last command's exit code.
    frontend_steps = [
        step
        for step in _steps(workflow)
        if "bun " in str(step.get("run", "")) or "bunx " in str(step.get("run", ""))
    ]
    assert len(frontend_steps) >= 4
    for step in frontend_steps:
        assert "\n" not in str(step["run"]).strip()


def test_release_trigger_is_version_tags():
    triggers = _trigger(_load(RELEASE))
    assert "push" in triggers
    assert "pull_request" not in triggers
    tags = triggers["push"]["tags"]
    assert any(str(pattern).startswith("v*") for pattern in tags)


def test_release_permissions_and_runner():
    workflow = _load(RELEASE)
    assert workflow["permissions"]["contents"] == "write"
    job = _job(workflow)
    assert job["runs-on"] == "windows-latest"
    assert _job_shell(workflow).lower() == "pwsh"


def test_release_checks_out_without_submodules():
    with_config = _checkout_step(_load(RELEASE)).get("with", {})
    assert str(with_config.get("submodules", "")).lower() == "false"


def test_release_secret_expressions_are_job_env():
    workflow = _load(RELEASE)
    env = _job(workflow).get("env", {})
    assert env["SIDECARS_TOKEN"] == "${{ secrets.SIDECARS_TOKEN }}"
    assert env["WINDOWS_CERT_PFX_BASE64"] == "${{ secrets.WINDOWS_CERT_PFX_BASE64 }}"
    assert env["WINDOWS_CERT_PFX_PASSWORD"] == "${{ secrets.WINDOWS_CERT_PFX_PASSWORD }}"
    assert "ALLOW_UNSIGNED_RELEASE" not in env
    for step in _steps(workflow):
        condition = str(step.get("if", ""))
        assert "secrets." not in condition
        assert "vars." not in condition


def test_release_inits_public_submodule_and_optional_sidecars():
    workflow = _load(RELEASE)
    run_text = _run_text(workflow)
    assert "git submodule update --init sd-scripts" in run_text
    assert "tools/rust34-downloader" in run_text
    assert "tools/rust-image-resizer" in run_text
    assert "insteadOf" in run_text
    assert "SIDECARS_TOKEN" in run_text
    assert "::notice::" in run_text
    assert "sidecar" in run_text.lower()
    submodule_step = _step_with(workflow, "tools/rust34-downloader")
    assert "SIDECARS_TOKEN" in str(submodule_step.get("run", ""))


def test_release_checks_tag_version():
    run_text = _run_text(_load(RELEASE))
    assert "scripts/version.py check --expect $v" in run_text
    assert "GITHUB_REF_NAME" in run_text
    assert "TrimStart" in run_text


def test_release_builds_with_build_ps1():
    run_text = _run_text(_load(RELEASE))
    assert "pwsh -File app/desktop/build.ps1" in run_text
    assert "-PreflightOnly" not in run_text
    uses = _uses(_load(RELEASE))
    assert any(use.startswith("astral-sh/setup-uv@") for use in uses)
    assert any(use.startswith("oven-sh/setup-bun@") for use in uses)
    assert "dtolnay/rust-toolchain@stable" not in uses
    assert any(use.startswith("Swatinem/rust-cache@") for use in uses)


def test_release_signing_is_optional_and_never_blocks_the_release():
    workflow = _load(RELEASE)
    run_text = _run_text(workflow)
    assert "ALLOW_UNSIGNED_RELEASE" not in run_text
    notice = _step_with(workflow, "UNSIGNED installer")
    notice_text = str(notice["run"])
    assert "WINDOWS_CERT_PFX_BASE64" in notice_text
    assert "WINDOWS_CERT_PFX_PASSWORD" in notice_text
    assert "SmartScreen" in notice_text
    assert "::notice::" in notice_text
    assert "exit 1" not in notice_text


def test_release_decodes_and_signs_with_sign_ps1():
    workflow = _load(RELEASE)
    run_text = _run_text(workflow)
    assert "FromBase64String" in run_text
    assert "sign.ps1" in run_text
    sign_step = _step_with(workflow, "sign.ps1")
    for parameter in ("-Installer", "-PfxPath", "-PfxPassword"):
        assert parameter in str(sign_step["run"])
    assert "WINDOWS_CERT_PFX_PASSWORD" in str(sign_step["run"])


def test_release_always_removes_pfx():
    workflow = _load(RELEASE)
    cleanup = [
        step
        for step in _steps(workflow)
        if "always()" in str(step.get("if", "")) and "Remove-Item" in str(step.get("run", ""))
    ]
    assert cleanup, "no always() cleanup step removes the decoded PFX"
    assert "pfx" in str(cleanup[0]["run"]).lower()


def test_release_locates_exactly_one_installer():
    run_text = _run_text(_load(RELEASE))
    assert "bundle/nsis" in run_text
    assert "*setup*.exe" in run_text
    assert "-ne 1" in run_text
    assert "GITHUB_OUTPUT" in run_text


def test_release_stages_a_space_free_asset_name():
    workflow = _load(RELEASE)
    assert "-replace ' ', '-'" in _run_text(workflow)
    hashes = _step_with(workflow, "Get-FileHash")
    assert "steps.asset.outputs.path" in str(hashes.get("env", {}))
    assert "steps.asset.outputs.name" in str(hashes.get("env", {}))
    publish = _step_with(workflow, "gh release create")
    assert "steps.asset.outputs.path" in str(publish.get("env", {}))


def test_release_writes_sha256sums_and_notes():
    run_text = _run_text(_load(RELEASE))
    assert "Get-FileHash" in run_text
    assert "SHA256" in run_text
    assert "SHA256SUMS.txt" in run_text
    assert "$hash  $name" in run_text
    assert "scripts/version.py notes" in run_text
    assert "release-notes.md" in run_text


def test_release_publishes_github_release():
    workflow = _load(RELEASE)
    publish = _step_with(workflow, "gh release create")
    run_text = str(publish["run"])
    assert "SHA256SUMS.txt" in run_text
    assert "release-notes.md" in run_text
    assert "--notes-file release-notes.md" in run_text
    assert "--title" in run_text
    assert "Anima Studio $v" in run_text
    assert publish.get("env", {}).get("GH_TOKEN") == "${{ github.token }}"
    assert "GITHUB_REF_NAME" in run_text
    assert "$LASTEXITCODE" in run_text


def test_workflow_run_blocks_parse_as_powershell():
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        import pytest

        pytest.skip("pwsh is not available")
    scripts = []
    for path in (CI, RELEASE):
        workflow = _load(path)
        for step in _steps(workflow):
            if "run" not in step:
                continue
            shell = str(step.get("shell", _job_shell(workflow))).lower()
            assert shell == "pwsh", f"{path.name}: non-pwsh shell {shell!r}"
            scripts.append(str(step["run"]))
    parser_script = (
        "$failed = 0; "
        "foreach ($file in Get-ChildItem -Path $env:SCRIPTS_DIR -Filter *.ps1) { "
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$file.FullName, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { $failed++; Write-Output \"FAIL $($file.Name)\"; "
        "$errors | ForEach-Object { Write-Output $_.Message } } }; "
        "Write-Output \"parse failures: $failed\"; exit ([int]($failed -gt 0))"
    )
    with tempfile.TemporaryDirectory(prefix="anima-workflow-ps-") as tmp:
        for index, text in enumerate(scripts):
            (Path(tmp) / f"step{index}.ps1").write_text(text, encoding="utf-8")
        env = dict(os.environ, SCRIPTS_DIR=tmp)
        result = subprocess.run(
            [pwsh, "-NoProfile", "-NonInteractive", "-Command", parser_script],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
    assert result.returncode == 0, result.stdout + result.stderr


def test_workflows_do_not_use_em_or_en_dashes():
    for path in (CI, RELEASE):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash in {path.name}"
        assert "\u2013" not in text, f"en dash in {path.name}"


def test_sign_script_contract():
    text = SIGN_SCRIPT.read_text(encoding="utf-8")
    for needle in (
        "param(",
        "$Installer",
        "$PfxPath",
        "$PfxPassword",
        "http://timestamp.digicert.com",
        "signtool.exe",
        "Windows Kits",
        "/fd SHA256",
        "/tr",
        "/td SHA256",
        "Get-AuthenticodeSignature",
        "Valid",
    ):
        assert needle in text, f"sign.ps1 is missing {needle!r}"
    assert "Write-Host" not in "\n".join(
        line for line in text.splitlines() if "PfxPassword" in line
    )


def test_sign_script_parses_with_powershell_parser():
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        import pytest

        pytest.skip("pwsh is not available")
    assert SIGN_SCRIPT.is_file(), "sign.ps1 is missing"
    script = (
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$env:SIGN_SCRIPT, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Output $_.Message }; exit 1 }"
    )
    env = dict(os.environ, SIGN_SCRIPT=str(SIGN_SCRIPT))
    result = subprocess.run(
        [pwsh, "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
