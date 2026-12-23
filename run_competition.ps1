# Usage: powershell -ExecutionPolicy Bypass -File .\run_competition.ps1 -SourceDir "C:\folder\with\the\csvs"
# Omit -SourceDir if the three CSVs are already in data\competition.
param([string]$SourceDir)
$ErrorActionPreference = "Stop"
if ($SourceDir) { $SourceDir = (Resolve-Path -LiteralPath $SourceDir).Path }
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "$step failed. Fix the problem above and rerun." } }

if (-not (Test-Path $py)) {
    python -m venv .venv
    Check "Creating .venv"
    & $py -m pip install -r requirements.txt
    Check "Installing requirements"
}

# data\demo is never touched
New-Item -ItemType Directory -Force data\competition | Out-Null
if ($SourceDir) {
    foreach ($f in "creators.csv", "posts.csv", "unseen_creators.csv") {
        Copy-Item -LiteralPath (Join-Path $SourceDir $f) -Destination data\competition\$f -Force
    }
}

& $py src\audit_dataset.py --data-dir data\competition
Check "Audit"
& $py src\competition_checks.py snapshot --data-dir data\competition
Check "Snapshot comparison"
& $py src\stream_auditor.py train --data-dir data\competition
Check "Training"
& $py src\stream_auditor.py once --data-dir data\competition
Check "Scoring"
& $py src\competition_checks.py review --data-dir data\competition
Check "Review sheet"
