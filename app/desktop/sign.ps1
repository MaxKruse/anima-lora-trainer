# Signs an Anima Studio installer with Authenticode (SHA256 digest plus an
# RFC 3161 timestamp) and verifies the result.
#
# Requirements: signtool.exe (Windows SDK Signing Tools) and a code-signing
# PFX certificate. The password goes to signtool through its /p switch and
# is never printed by this script.
#
# Usage:
#   pwsh -File app/desktop/sign.ps1 -Installer <setup.exe> -PfxPath <cert.pfx> -PfxPassword <password>
#   Optional: -TimestampUrl <url> (default http://timestamp.digicert.com)

param(
    [Parameter(Mandatory = $true)][string]$Installer,
    [Parameter(Mandatory = $true)][string]$PfxPath,
    [Parameter(Mandatory = $true)][string]$PfxPassword,
    [string]$TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"

function Find-SignTool {
    $command = Get-Command "signtool.exe" -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }
    $kitsBin = "C:\Program Files (x86)\Windows Kits\10\bin"
    if (Test-Path -LiteralPath $kitsBin) {
        # Newest SDK version first; lexical order matches version order for
        # the 10.0.<build>.<rev> folder names shipped by the Windows SDK.
        $candidate = Get-ChildItem -Path (Join-Path $kitsBin "*\x64\signtool.exe") -ErrorAction SilentlyContinue |
            Sort-Object -Property FullName -Descending |
            Select-Object -First 1
        if ($candidate) {
            return $candidate.FullName
        }
    }
    return $null
}

if (-not (Test-Path -LiteralPath $Installer -PathType Leaf)) {
    throw "Installer not found: $Installer"
}
if (-not (Test-Path -LiteralPath $PfxPath -PathType Leaf)) {
    throw "PFX certificate not found: $PfxPath"
}

$signtool = Find-SignTool
if (-not $signtool) {
    throw "signtool.exe not found in PATH or under 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64'. Install the Windows SDK Signing Tools."
}

Write-Host "Signing $Installer"
Write-Host "Signer tool: $signtool"
& $signtool sign /fd SHA256 /f $PfxPath /p $PfxPassword /tr $TimestampUrl /td SHA256 $Installer
if ($LASTEXITCODE -ne 0) {
    throw "signtool sign failed with exit code $LASTEXITCODE"
}

$signature = Get-AuthenticodeSignature -FilePath $Installer
$signer = $signature.SignerCertificate
$signerSubject = if ($signer) { $signer.Subject } else { "(no signer certificate)" }
if ($signature.Status -ne "Valid") {
    Write-Host "Signature status: $($signature.Status)"
    Write-Host "Signer: $signerSubject"
    Write-Host "Status message: $($signature.StatusMessage)"
    exit 1
}
$timestamp = "not timestamped"
if ($signature.TimeStamperCertificate) {
    $timestamp = "$($signature.TimeStamperCertificate.NotBefore.ToString("u")) (UTC, signer: $($signature.TimeStamperCertificate.Subject))"
}
Write-Host "Signature status: Valid"
Write-Host "Signer: $signerSubject"
Write-Host "Timestamp: $timestamp"
exit 0
