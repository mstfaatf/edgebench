<#
.SYNOPSIS
    Build the Windows ARM64 release zip: edgebench.exe, ONNX Runtime and a small
    test model, without the Qualcomm QNN files.

.DESCRIPTION
    1. Builds edgebench.exe from scratch (cmake --build --clean-first, Release).
    2. Assembles dist\edgebench-<version>-win-arm64\ from an explicit list of files
       (nothing is picked up by a pattern, so models, datasets, references and local
       results can never end up in the package).
    3. Writes dist\edgebench-<version>-win-arm64.zip and dist\SHA256SUMS.txt.

    The QNN execution provider and backend libraries are not packaged: they are
    Qualcomm software that may not be redistributed on their own, and get_qnn.ps1
    (in the zip) downloads them from the pinned onnxruntime-qnn release.

    Needs a Visual Studio 2022 ARM64 toolchain, the output of
    scripts\fetch_deps.ps1, and the autoencoder models from
    scripts\prepare_autoencoder.py (checked against models\manifest.json).

    The zip is written deterministically: entries in sorted order, fixed
    timestamps (the commit time), forward-slash names. The same inputs give the
    same zip; two separate builds of edgebench.exe differ only if the compiler
    embeds something that changes between builds (reported at the end).

.PARAMETER SkipBuild
    Package the executable that is already built.

.PARAMETER AllowDirty
    Package although the working tree has uncommitted changes (the executable then
    reports a dirty build, so do not publish such a package).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\package_release.ps1
#>
[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$AllowDirty
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo

function Stop-Script([string]$Message) {
    Write-Host "error: $Message" -ForegroundColor Red
    exit 1
}
function Get-Sha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

# ------------------------------------------------------------------ version, tree
$cmakeText = Get-Content -LiteralPath (Join-Path $Repo 'CMakeLists.txt') -Raw
if ($cmakeText -notmatch 'VERSION\s+(\d+\.\d+\.\d+)') { Stop-Script 'No project VERSION in CMakeLists.txt.' }
$Version = $Matches[1]
$Name = "edgebench-$Version-win-arm64"

$dirty = (git status --porcelain)
if ($dirty -and -not $AllowDirty) {
    Stop-Script "The working tree has uncommitted changes; commit them first (or pass -AllowDirty for a test package).`n$($dirty -join "`n")"
}
$Commit = (git rev-parse HEAD).Trim()
$CommitTime = [DateTimeOffset]::FromUnixTimeSeconds([int64](git log -1 --format=%ct)).ToUniversalTime()
Write-Host "EdgeBench $Version, commit $($Commit.Substring(0, 12)), $($CommitTime.ToString('u'))"

# ------------------------------------------------------------------ build
$BinDir = Join-Path $Repo 'build\arm64-release\bin\Release'
if (-not $SkipBuild) {
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        $dev = Get-ChildItem "$env:ProgramFiles\Microsoft Visual Studio\2022\*\Common7\Tools\Launch-VsDevShell.ps1" |
            Select-Object -First 1
        if (-not $dev) { Stop-Script 'cmake not found and no Visual Studio 2022 developer shell either.' }
        & $dev.FullName -Arch arm64 -SkipAutomaticLocation 2>$null | Out-Null
        Set-Location $Repo
    }
    Write-Host 'Building edgebench.exe (Release, clean) ...'
    cmake --preset arm64-release | Out-Host
    if ($LASTEXITCODE -ne 0) { Stop-Script 'cmake configure failed.' }
    cmake --build --preset arm64-release --clean-first --target edgebench | Out-Host
    if ($LASTEXITCODE -ne 0) { Stop-Script 'build failed.' }
}
$Exe = Join-Path $BinDir 'edgebench.exe'
if (-not (Test-Path -LiteralPath $Exe)) { Stop-Script "$Exe not found." }

# ONNX Runtime files: the pinned ones.
$Pins = Get-Content -LiteralPath (Join-Path $Repo 'cmake\bundle-pins.json') -Raw | ConvertFrom-Json
foreach ($f in $Pins.onnxruntime.files.arm64) {
    $p = Join-Path $BinDir $f.name
    if (-not (Test-Path -LiteralPath $p) -or (Get-Sha256 $p) -ne $f.sha256) {
        Stop-Script "$($f.name) next to edgebench.exe does not match its pin in cmake\bundle-pins.json."
    }
}

# The autoencoder files, checked against the committed model manifest.
$Manifest = Get-Content -LiteralPath (Join-Path $Repo 'models\manifest.json') -Raw | ConvertFrom-Json
$ModelFiles = @('conv1d_autoencoder/conv1d_autoencoder_fp32_b1.onnx', 'conv1d_autoencoder/conv1d_autoencoder_int8_b1.onnx')
foreach ($m in $ModelFiles) {
    $entry = $Manifest.files | Where-Object { $_.file -eq $m }
    if (-not $entry) { Stop-Script "$m is not in models\manifest.json." }
    $p = Join-Path $Repo ('models\' + $m.Replace('/', '\'))
    if (-not (Test-Path -LiteralPath $p)) { Stop-Script "$p not found; run scripts\prepare_autoencoder.py." }
    if ((Get-Sha256 $p) -ne $entry.sha256) { Stop-Script "$m does not match models\manifest.json." }
}

# ------------------------------------------------------------------ the allowlist
# destination (relative to the package root) <- source (relative to the repository)
$Allow = [ordered]@{
    'edgebench.exe'                                    = 'build\arm64-release\bin\Release\edgebench.exe'
    'onnxruntime.dll'                                  = 'build\arm64-release\bin\Release\onnxruntime.dll'
    'onnxruntime_providers_shared.dll'                 = 'build\arm64-release\bin\Release\onnxruntime_providers_shared.dll'
    'licenses/onnxruntime/LICENSE'                     = 'third_party\onnxruntime\LICENSE'
    'licenses/onnxruntime/ThirdPartyNotices.txt'       = 'third_party\onnxruntime\ThirdPartyNotices.txt'
    'get_qnn.ps1'                                      = 'scripts\get_qnn.ps1'
    'bundle-pins.json'                                 = 'cmake\bundle-pins.json'
    'models/conv1d_autoencoder_fp32_b1.onnx'           = 'models\conv1d_autoencoder\conv1d_autoencoder_fp32_b1.onnx'
    'models/conv1d_autoencoder_fp32_b1.recipe.json'    = 'models\conv1d_autoencoder\conv1d_autoencoder_fp32_b1.recipe.json'
    'models/conv1d_autoencoder_int8_b1.onnx'           = 'models\conv1d_autoencoder\conv1d_autoencoder_int8_b1.onnx'
    'models/conv1d_autoencoder_int8_b1.recipe.json'    = 'models\conv1d_autoencoder\conv1d_autoencoder_int8_b1.recipe.json'
    'README-release.md'                                = 'release\README-release.md'
    'LICENSE'                                          = 'LICENSE'
    'THIRD_PARTY_NOTICES.md'                           = 'THIRD_PARTY_NOTICES.md'
}

$Dist = Join-Path $Repo 'dist'
$Stage = Join-Path $Dist $Name
if (Test-Path -LiteralPath $Stage) { Remove-Item -LiteralPath $Stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null
foreach ($dest in $Allow.Keys) {
    $src = Join-Path $Repo $Allow[$dest]
    if (-not (Test-Path -LiteralPath $src)) { Stop-Script "$($Allow[$dest]) not found." }
    $target = Join-Path $Stage ($dest.Replace('/', '\'))
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Copy-Item -LiteralPath $src -Destination $target
}
# Text files are shipped with the line endings .gitattributes defines (LF; CRLF for
# PowerShell scripts), whatever the checkout's autocrlf did, so the zip does not
# depend on the machine. The license files under licenses\ are copied as they are.
foreach ($dest in $Allow.Keys) {
    if ($dest -like 'licenses/*') { continue }
    if ($dest -match '\.(md|json|txt|ps1)$' -or $dest -eq 'LICENSE') {
        $target = Join-Path $Stage ($dest.Replace('/', '\'))
        $text = [System.IO.File]::ReadAllText($target, [System.Text.Encoding]::UTF8).Replace("`r`n", "`n")
        if ($dest -like '*.ps1') { $text = $text.Replace("`n", "`r`n") }
        [System.IO.File]::WriteAllBytes($target, (New-Object System.Text.UTF8Encoding($false)).GetBytes($text))
    }
}

# ------------------------------------------------------------------ the zip
$ZipPath = Join-Path $Dist "$Name.zip"
if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
[string[]]$files = @(Get-ChildItem -LiteralPath $Stage -Recurse -File |
    ForEach-Object { $_.FullName.Substring($Stage.Length + 1).Replace('\', '/') })
[Array]::Sort($files, [StringComparer]::Ordinal)
$stream = [System.IO.File]::Open($ZipPath, [System.IO.FileMode]::CreateNew)
try {
    $zip = New-Object System.IO.Compression.ZipArchive($stream, [System.IO.Compression.ZipArchiveMode]::Create)
    foreach ($rel in $files) {
        $entry = $zip.CreateEntry("$Name/$rel", [System.IO.Compression.CompressionLevel]::Optimal)
        $entry.LastWriteTime = $CommitTime
        $in = [System.IO.File]::OpenRead((Join-Path $Stage $rel.Replace('/', '\')))
        $out = $entry.Open()
        try { $in.CopyTo($out) } finally { $out.Dispose(); $in.Dispose() }
    }
    $zip.Dispose()
} finally {
    $stream.Dispose()
}

$ZipHash = Get-Sha256 $ZipPath
$SumsPath = Join-Path $Dist 'SHA256SUMS.txt'
[System.IO.File]::WriteAllText($SumsPath, "$ZipHash  $Name.zip`n", (New-Object System.Text.UTF8Encoding($false)))

# ------------------------------------------------------------------ report
Write-Host ""
Write-Host "Package files ($($files.Count)):"
foreach ($rel in $files) {
    $p = Join-Path $Stage $rel.Replace('/', '\')
    Write-Host ("  {0,12:N0}  {1}  {2}" -f (Get-Item -LiteralPath $p).Length, (Get-Sha256 $p).Substring(0, 12), $rel)
}
Write-Host ""
Write-Host ("{0}  {1:N0} bytes ({2:N2} MiB)" -f $ZipPath, (Get-Item -LiteralPath $ZipPath).Length, ((Get-Item -LiteralPath $ZipPath).Length / 1MB))
Write-Host "SHA256  $ZipHash"
Write-Host "Written $SumsPath"
