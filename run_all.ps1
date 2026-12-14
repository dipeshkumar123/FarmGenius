# Start the FarmGenius backend (src/) and the React SPA for local development.
# Usage:  .\run_all.ps1   (from the repository root, after `pip install -r requirements.txt`)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Python venv not found at .venv. Create it and install requirements first." -ForegroundColor Red
    exit 1
}

Write-Host "Starting backend (src.app)..." -ForegroundColor Green
Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$root'; & '$python' -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload"
)

Write-Host "Starting frontend (Vite)..." -ForegroundColor Green
Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$root\frontend'; npm run dev"
)

Write-Host "Backend API:     http://127.0.0.1:8000/api/health" -ForegroundColor Cyan
Write-Host "API docs (dev):  http://127.0.0.1:8000/docs" -ForegroundColor Cyan
Write-Host "Frontend:        http://localhost:5173" -ForegroundColor Cyan
