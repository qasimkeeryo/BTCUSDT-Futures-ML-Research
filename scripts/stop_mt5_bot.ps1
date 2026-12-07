# Stop MT5 bot and disarm autostart.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$flag = Join-Path $Root "logs\mt5_bot_autostart.flag"
Remove-Item $flag -Force -ErrorAction SilentlyContinue

$env:PYTHONPATH = Join-Path $Root "src"
$python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "venv python not found. Expected: $python"
}

$stopper = Join-Path $Root "scripts\_stop_mt5_bot.py"
& $python $stopper
