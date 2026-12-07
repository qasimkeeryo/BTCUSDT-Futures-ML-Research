# Start the frozen 1h MT5 demo bot in the background (independent of Streamlit).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:PYTHONPATH = Join-Path $Root "src"
$python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "venv python not found. Expected: $python"
}

Write-Host "Using Python: $python"

New-Item -ItemType Directory -Force -Path (Join-Path $Root "logs") | Out-Null
Set-Content -Path (Join-Path $Root "logs\mt5_bot_autostart.flag") -Value (Get-Date).ToString("o") -Encoding utf8

$starter = Join-Path $Root "scripts\_start_mt5_bot.py"
& $python $starter
if ($LASTEXITCODE -ne 0) {
    throw "start failed with exit code $LASTEXITCODE"
}
