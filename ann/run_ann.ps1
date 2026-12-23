$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "Could not find .venv. Activate your project environment or run this script with Python available." -ForegroundColor Yellow
    exit 1
}
$Python = ".\.venv\Scripts\python.exe"
Write-Host "RiverInsight ANN: checking data and spatial folds..." -ForegroundColor Cyan
& $Python "ann\train_ann.py" --dry-run
if ($LASTEXITCODE -ne 0) { throw "ANN dry-run failed. No training was started." }
Write-Host ""
Write-Host "Starting ANN cross-validation..." -ForegroundColor Cyan
& $Python "ann\train_ann.py"
if ($LASTEXITCODE -ne 0) { throw "ANN training failed. Check the error above." }
Write-Host ""
Write-Host "Finished. Reports: reports\metrics\ann" -ForegroundColor Green
