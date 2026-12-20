"""End-to-end test for app/desktop/sign.ps1 (0.14).

Uses a throwaway self-signed code-signing certificate in CurrentUser\\My,
trusts it in CurrentUser\\Root for the duration of the test, signs a copy
of a small Windows executable, and verifies the signature. Every
certificate and temp file is removed in finally blocks, also on failure.
Skipped when the tools or the trust operation are unavailable.
Opt-in only (set ANIMA_RUN_SIGN_TEST=1): trusting the throwaway certificate
temporarily raises a Windows certificate-install confirmation popup, so this
integration test runs at release/RC time, not in the default suite or CI.

The signed copy is the running interpreter's launcher, not a system file:
system binaries are also covered by a Windows catalog signature, which
Get-AuthenticodeSignature reports instead of the embedded signature.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SIGN_SCRIPT = ROOT / "app" / "desktop" / "sign.ps1"


def _run_pwsh(
    pwsh: str, script: str, env: dict | None = None, timeout: int = 120
) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=full_env,
    )


def _has_signtool() -> bool:
    if shutil.which("signtool.exe") or shutil.which("signtool"):
        return True
    kits = Path(r"C:\Program Files (x86)\Windows Kits\10\bin")
    return bool(list(kits.glob("*/x64/signtool.exe")))


def _has_cert_tooling(pwsh: str) -> bool:
    result = _run_pwsh(
        pwsh,
        "$cmd = Get-Command New-SelfSignedCertificate -ErrorAction SilentlyContinue; "
        "if (-not $cmd) { exit 1 }",
    )
    return result.returncode == 0


def _create_cert(pwsh: str, subject: str) -> str | None:
    result = _run_pwsh(
        pwsh,
        "New-SelfSignedCertificate -Type CodeSigningCert "
        f"-Subject '{subject}' "
        "-CertStoreLocation 'Cert:\\CurrentUser\\My' "
        "-KeyExportPolicy Exportable -KeyAlgorithm RSA -KeyLength 2048 "
        "-NotAfter (Get-Date).AddHours(2) | "
        "Select-Object -ExpandProperty Thumbprint",
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return result.stdout.strip().splitlines()[-1].strip()


def _export_pfx(
    pwsh: str, thumbprint: str, password: str, pfx_path: Path
) -> subprocess.CompletedProcess:
    return _run_pwsh(
        pwsh,
        "$password = ConvertTo-SecureString -String $env:PFX_PASSWORD "
        "-Force -AsPlainText; "
        'Export-PfxCertificate -Cert "Cert:\\CurrentUser\\My\\$env:CERT_THUMBPRINT" '
        "-FilePath $env:PFX_PATH -Password $password | Out-Null",
        env={
            "PFX_PASSWORD": password,
            "CERT_THUMBPRINT": thumbprint,
            "PFX_PATH": str(pfx_path),
        },
    )


def _trust_cert(pwsh: str, thumbprint: str) -> bool:
    try:
        result = _run_pwsh(
            pwsh,
            '$cert = Get-Item "Cert:\\CurrentUser\\My\\$env:CERT_THUMBPRINT"; '
            "$store = New-Object System.Security.Cryptography.X509Certificates."
            "X509Store('Root', 'CurrentUser'); "
            "$store.Open('ReadWrite'); "
            "try { $store.Add($cert) } finally { $store.Close() }",
            env={"CERT_THUMBPRINT": thumbprint},
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def _sign(
    pwsh: str, payload: Path, pfx_path: Path, password: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SIGN_SCRIPT),
            "-Installer",
            str(payload),
            "-PfxPath",
            str(pfx_path),
            "-PfxPassword",
            password,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )


def _verify(pwsh: str, payload: Path) -> subprocess.CompletedProcess:
    return _run_pwsh(
        pwsh,
        "$sig = Get-AuthenticodeSignature -FilePath $env:PAYLOAD; "
        'Write-Output "Status=$($sig.Status)"; '
        'Write-Output "Subject=$($sig.SignerCertificate.Subject)"; '
        "if ($sig.Status -ne 'Valid') { exit 1 }",
        env={"PAYLOAD": str(payload)},
    )


def _remove_cert(pwsh: str, thumbprint: str) -> bool:
    env = {"CERT_THUMBPRINT": thumbprint}
    _run_pwsh(
        pwsh,
        "$thumb = $env:CERT_THUMBPRINT; "
        '$cert = Get-Item "Cert:\\CurrentUser\\My\\$thumb" -ErrorAction SilentlyContinue; '
        "if ($cert) { "
        "$store = New-Object System.Security.Cryptography.X509Certificates.X509Store("
        "'Root', 'CurrentUser'); "
        "$store.Open('ReadWrite'); "
        "try { $store.Remove($cert) } finally { $store.Close() }; "
        'Remove-Item "Cert:\\CurrentUser\\My\\$thumb" -Force -ErrorAction SilentlyContinue }',
        env=env,
    )
    check = _run_pwsh(
        pwsh,
        "$found = Get-ChildItem Cert:\\CurrentUser\\My, Cert:\\CurrentUser\\Root | "
        "Where-Object { $_.Thumbprint -eq $env:CERT_THUMBPRINT }; "
        "if ($found) { exit 1 }",
        env=env,
    )
    return check.returncode == 0


@pytest.mark.skipif(sys.platform != "win32", reason="sign.ps1 targets Windows")
@pytest.mark.skipif(
    os.environ.get("ANIMA_RUN_SIGN_TEST") != "1",
    reason="opt-in signing integration test (set ANIMA_RUN_SIGN_TEST=1 at release time)",
)
def test_sign_ps1_with_self_signed_certificate():
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("pwsh is not available")
    assert SIGN_SCRIPT.is_file(), "app/desktop/sign.ps1 is missing"
    if not _has_signtool():
        pytest.skip("signtool.exe is not available")
    payload_source = Path(sys.executable)
    if not payload_source.is_file():
        pytest.skip("no Windows executable available to sign")
    if not _has_cert_tooling(pwsh):
        pytest.skip("New-SelfSignedCertificate is not available")

    password = "Test-" + uuid.uuid4().hex
    subject = "Anima Studio Test " + uuid.uuid4().hex
    thumbprint = None
    with tempfile.TemporaryDirectory(prefix="anima-sign-test-") as tmp:
        temp_dir = Path(tmp)
        pfx_path = temp_dir / "test.pfx"
        payload = temp_dir / "payload.exe"
        shutil.copyfile(payload_source, payload)
        try:
            thumbprint = _create_cert(pwsh, "CN=" + subject)
            if thumbprint is None:
                pytest.skip("cannot create a test certificate")
            exported = _export_pfx(pwsh, thumbprint, password, pfx_path)
            assert exported.returncode == 0, exported.stdout + exported.stderr
            if not _trust_cert(pwsh, thumbprint):
                pytest.skip("cannot trust the test certificate")
            signed = _sign(pwsh, payload, pfx_path, password)
            assert signed.returncode == 0, (
                f"sign.ps1 failed (exit {signed.returncode})\n"
                f"stdout:\n{signed.stdout}\nstderr:\n{signed.stderr}"
            )
            assert password not in signed.stdout
            assert password not in signed.stderr
            assert subject in signed.stdout
            assert "Timestamp:" in signed.stdout
            verified = _verify(pwsh, payload)
            assert verified.returncode == 0, verified.stdout + verified.stderr
            assert "Status=Valid" in verified.stdout
            assert f"Subject=CN={subject}" in verified.stdout
        finally:
            if thumbprint:
                assert _remove_cert(pwsh, thumbprint), (
                    "test certificate was left in the CurrentUser store"
                )
