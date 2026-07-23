# Best-effort download of a portable ffmpeg build into tools\ffmpeg\bin.
# Never fatal: the app works without this (it only enables an optional
# corrupt-file pre-check); if it fails, we just say so and move on.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$destBin = Join-Path $root "tools\ffmpeg\bin"

if (Test-Path (Join-Path $destBin "ffmpeg.exe")) {
    Write-Host "ffmpeg already present, skipping download."
    exit 0
}

try {
    Write-Host "Downloading ffmpeg (one-time, a couple of minutes)..."
    $ProgressPreference = "SilentlyContinue"
    $zipPath = Join-Path $env:TEMP "ubt_ffmpeg.zip"
    $extractPath = Join-Path $env:TEMP "ubt_ffmpeg_extract"

    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $zipPath -UseBasicParsing
    if (Test-Path $extractPath) { Remove-Item $extractPath -Recurse -Force }
    Expand-Archive -Path $zipPath -DestinationPath $extractPath -Force

    $ffmpegExe = Get-ChildItem -Path $extractPath -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
    if (-not $ffmpegExe) {
        throw "ffmpeg.exe not found in downloaded archive"
    }

    New-Item -ItemType Directory -Force -Path $destBin | Out-Null
    Copy-Item -Path (Join-Path $ffmpegExe.DirectoryName "*.exe") -Destination $destBin -Force

    Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
    Remove-Item $extractPath -Recurse -Force -ErrorAction SilentlyContinue

    Write-Host "ffmpeg ready."
}
catch {
    Write-Host "Could not download ffmpeg automatically ($($_.Exception.Message))."
    Write-Host "This is optional - the app will still work without it."
}
