# Start CausalTwin Backend (Django ASGI) and Frontend (React + Vite)
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$NodeDir = "C:\Program Files\nodejs"
if (Test-Path $NodeDir) {
    $env:PATH = "$NodeDir;$env:PATH"
}

Write-Host "Starting Django ASGI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$Backend = Start-Process -FilePath "uv" `
    -ArgumentList "run", "--no-sync", "uvicorn", "config.asgi:application", "--app-dir", "backend", "--reload", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $RootDir `
    -PassThru

Write-Host "Starting React + Vite frontend on http://localhost:5173 ..." -ForegroundColor Cyan
$Frontend = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory (Join-Path $RootDir "frontend") `
    -PassThru

Write-Host "Both servers started (Backend PID: $($Backend.Id), Frontend PID: $($Frontend.Id))." -ForegroundColor Green
Write-Host "Open http://localhost:5173 in your browser." -ForegroundColor Green
