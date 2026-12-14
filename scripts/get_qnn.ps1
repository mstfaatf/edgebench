<#
.SYNOPSIS
    Download the Qualcomm QNN files EdgeBench needs for NPU runs and put them
    next to edgebench.exe.

.DESCRIPTION
    EdgeBench's release zip does not contain the QNN execution provider and the
    QNN backend libraries: the backend libraries are Qualcomm software under
    Qualcomm's own license (the "AI Stack License", Qualcomm_LICENSE.pdf in the
    archive), which does not allow redistributing them on their own. This script
    downloads the official onnxruntime-qnn release archive pinned in
    bundle-pins.json, checks its SHA256, shows where the license is, and copies
    exactly the files pinned in bundle-pins.json:

        onnxruntime_providers_qnn.dll (the QNN execution provider), QnnHtp.dll,
        QnnHtpPrepare.dll, QnnSystem.dll, the QnnHtpV*Stub.dll host libraries,
        and the libQnnHtpV*Skel.so / libqnnhtpv*.cat files the NPU runs its code
        from (without them the backend falls back to copies in the display driver
        store, which EdgeBench rejects because they are not the pinned files)

    plus Qualcomm_LICENSE.pdf next to edgebench.exe and the archive's LICENSE and
    ThirdPartyNotices.txt under licenses\onnxruntime-qnn\. Every copied file is
    checked against the SHA256 in bundle-pins.json. Finally it runs
    `edgebench doctor --require-npu`; the exit code is doctor's.

    The versions and hashes are read from bundle-pins.json: the copy next to this
    script in the release zip, or cmake\bundle-pins.json when the script runs from
    a source checkout (scripts\get_qnn.ps1), the same file scripts\fetch_deps.ps1
    and the build use.

    Safe to re-run: if the pinned files are already in place it downloads nothing.

.PARAMETER Destination
    The directory with edgebench.exe. Default: the directory of this script (release
    zip), or build\arm64-release\bin\Release in a source checkout.

.PARAMETER Archive
    Use this already downloaded archive instead of downloading (offline machines).
    It must still match the pinned SHA256.

.PARAMETER Force
    Copy the files again even if they are already in place.

.PARAMETER SkipDoctor
    Do not run `edgebench doctor --require-npu` afterwards.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File get_qnn.ps1
#>
[CmdletBinding()]
param(
    [string]$Destination,
    [string]$Archive,
    [switch]$Force,
    [switch]$SkipDoctor
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Stop-Script([string]$Message) {
    Write-Host "error: $Message" -ForegroundColor Red
    exit 1
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

# Where things are: a release zip (everything next to this script) or a checkout.
$PinsFile = Join-Path $PSScriptRoot 'bundle-pins.json'
$InCheckout = -not (Test-Path -LiteralPath $PinsFile)
if ($InCheckout) {
    $PinsFile = Join-Path (Split-Path -Parent $PSScriptRoot) 'cmake\bundle-pins.json'
}
if (-not (Test-Path -LiteralPath $PinsFile)) {
    Stop-Script "bundle-pins.json not found next to this script or in cmake\ of a checkout."
}
if (-not $Destination) {
    $Destination = if ($InCheckout) {
        Join-Path (Split-Path -Parent $PSScriptRoot) 'build\arm64-release\bin\Release'
    } else { $PSScriptRoot }
}
$exe = Join-Path $Destination 'edgebench.exe'
if (-not (Test-Path -LiteralPath $exe)) {
    Stop-Script "edgebench.exe not found in $Destination. Pass -Destination with the directory that contains it."
}

$Pins = Get-Content -LiteralPath $PinsFile -Raw | ConvertFrom-Json
$Qnn = $Pins.onnxruntime_qnn
$Files = @($Qnn.files.arm64)
$Version = $Qnn.version
$LicenseDir = Join-Path $Destination 'licenses\onnxruntime-qnn'
$LicensePdf = Join-Path $Destination 'Qualcomm_LICENSE.pdf'

function Test-Installed {
    foreach ($f in $Files) {
        $p = Join-Path $Destination $f.name
        if (-not (Test-Path -LiteralPath $p)) { return $false }
        if ((Get-Sha256 $p) -ne $f.sha256) { return $false }
    }
    return (Test-Path -LiteralPath $LicensePdf)
}

function Invoke-Doctor {
    if ($SkipDoctor) { return 0 }
    Write-Host ""
    Write-Host "Running: edgebench doctor --require-npu"
    & $exe doctor --require-npu | Out-Host
    return $LASTEXITCODE
}

Write-Host "EdgeBench: QNN files $Version (onnxruntime-qnn release) for $Destination"

if ((-not $Force) -and (Test-Installed)) {
    Write-Host "The $($Files.Count) pinned QNN files are already in place and match their SHA256 pins; nothing to download."
    exit (Invoke-Doctor)
}

# 1. The archive: given, or downloaded, and always checked against the pinned hash.
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("edgebench-qnn-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
try {
    if ($Archive) {
        if (-not (Test-Path -LiteralPath $Archive)) { Stop-Script "Archive not found: $Archive" }
        $zipPath = (Resolve-Path -LiteralPath $Archive).Path
    } else {
        $zipPath = Join-Path $work $Qnn.archive.file
        Write-Host "Downloading $($Qnn.archive.url)"
        try {
            Invoke-WebRequest -Uri $Qnn.archive.url -OutFile $zipPath -UseBasicParsing
        } catch {
            Stop-Script ("Could not download $($Qnn.archive.url): $($_.Exception.Message)`n" +
                "Check the network connection, or download that file in a browser and run this " +
                "script again with -Archive <path to the .zip>.")
        }
    }
    $actual = Get-Sha256 $zipPath
    if ($actual -ne $Qnn.archive.sha256) {
        Stop-Script ("SHA256 mismatch for $zipPath`n  expected $($Qnn.archive.sha256)`n  actual   $actual`n" +
            "Nothing was copied.")
    }
    Write-Host "SHA256 of the archive matches the pin ($($Qnn.archive.sha256.Substring(0, 12))...)."

    # 2. Unpack to a scratch directory (nothing is copied yet).
    $unpacked = Join-Path $work 'archive'
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $unpacked)

    $pdf = Join-Path $unpacked 'Qualcomm_LICENSE.pdf'
    if (-not (Test-Path -LiteralPath $pdf)) { Stop-Script "The archive has no Qualcomm_LICENSE.pdf; refusing to copy its files." }
    foreach ($f in $Files) {
        $src = Join-Path $unpacked $f.name
        if (-not (Test-Path -LiteralPath $src)) { Stop-Script "$($f.name) is not in the archive." }
        if ((Get-Sha256 $src) -ne $f.sha256) { Stop-Script "$($f.name) does not match its pinned SHA256. Nothing was copied." }
    }

    # 3. The license notice, before anything is copied.
    Write-Host ""
    Write-Host "================================================================================"
    Write-Host " The QNN backend libraries you are about to copy (QnnHtp*.dll, QnnSystem.dll,"
    Write-Host " libQnnHtp*Skel.so) are Qualcomm software under Qualcomm's 'AI Stack License'"
    Write-Host " (Terms and Conditions of Use), not under EdgeBench's MIT license. The license"
    Write-Host " text is Qualcomm_LICENSE.pdf; it is copied first, to:"
    Write-Host "     $LicensePdf"
    Write-Host " By using these files you accept those terms. They allow use for developing"
    Write-Host " applications and for benchmarking; they do not allow redistributing the"
    Write-Host " libraries on their own."
    Write-Host " onnxruntime_providers_qnn.dll is MIT-licensed (licenses\onnxruntime-qnn\LICENSE)."
    Write-Host "================================================================================"
    Write-Host ""

    # 4. Copy exactly the pinned files, the license and the notices.
    New-Item -ItemType Directory -Force -Path $LicenseDir | Out-Null
    Copy-Item -LiteralPath $pdf -Destination $LicensePdf -Force
    Write-Host "  copied Qualcomm_LICENSE.pdf"
    foreach ($f in $Files) {
        Copy-Item -LiteralPath (Join-Path $unpacked $f.name) -Destination (Join-Path $Destination $f.name) -Force
        if ((Get-Sha256 (Join-Path $Destination $f.name)) -ne $f.sha256) {
            Stop-Script "$($f.name) does not match its pin after copying."
        }
        Write-Host "  copied $($f.name)"
    }
    foreach ($n in 'LICENSE', 'ThirdPartyNotices.txt') {
        $src = Join-Path $unpacked $n
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination (Join-Path $LicenseDir $n) -Force }
    }
    Write-Host "  copied licenses\onnxruntime-qnn\LICENSE, licenses\onnxruntime-qnn\ThirdPartyNotices.txt"
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

exit (Invoke-Doctor)
