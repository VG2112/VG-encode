param()
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $basePython = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (-not (Test-Path -LiteralPath $basePython)) {
        $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($pythonCommand -and $pythonCommand.Source -notlike "*\WindowsApps\*") {
            $basePython = $pythonCommand.Source
        }
    }
    if (-not (Test-Path -LiteralPath $basePython)) {
        throw "Python 3.12 was not found. Install Python 3.12, then run this script again."
    }
    & $basePython -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the project Python environment." }
}

if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot ".venv\Lib\site-packages\pandas"))) {
    Write-Host "Installing the project's Python packages..."
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Package installation failed." }
}

function Invoke-PythonStep {
    param([string]$Name, [string[]]$Arguments)
    Write-Host "`n=== $Name ===" -ForegroundColor Cyan
    & $python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Name failed. See the message above." }
}

$dataDir = Join-Path $PSScriptRoot "data\competition"
$required = @("creators.csv", "posts.csv", "unseen_creators.csv")
$present = @($required | Where-Object { Test-Path -LiteralPath (Join-Path $dataDir $_) })

if ($present.Count -eq $required.Count) {
    Write-Host "Found the three competition CSVs. Running the competition workflow." -ForegroundColor Green
    Invoke-PythonStep "Dataset quality audit" @("src\audit_dataset.py", "--data-dir", $dataDir)
    Invoke-PythonStep "Frozen competition snapshot check" @("src\competition_checks.py", "snapshot", "--data-dir", $dataDir)
    Invoke-PythonStep "Train local auditor" @("src\stream_auditor.py", "train", "--data-dir", $dataDir)
    Invoke-PythonStep "Score development creators" @("src\stream_auditor.py", "once", "--data-dir", $dataDir)
    Invoke-PythonStep "Create manual review sheet" @("src\competition_checks.py", "review", "--data-dir", $dataDir)
    Write-Host "`nReview the flagged rows in: $(Join-Path $dataDir 'review_log.csv')" -ForegroundColor Green
} elseif ($present.Count -eq 0) {
    $dataDir = Join-Path $PSScriptRoot "data\demo"
    Write-Warning "Competition CSVs are not in data\competition. Running the clearly labeled synthetic demo; these results are not for real project decisions."
    Invoke-PythonStep "Create synthetic demo CSVs" @("src\create_demo_data.py", "--output-dir", $dataDir)
    Invoke-PythonStep "Dataset quality audit" @("src\audit_dataset.py", "--data-dir", $dataDir)
    Invoke-PythonStep "Train demo auditor" @("src\stream_auditor.py", "train", "--data-dir", $dataDir)
    Invoke-PythonStep "Score demo creators" @("src\stream_auditor.py", "once", "--data-dir", $dataDir)
    Invoke-PythonStep "Create demo review sheet" @("src\competition_checks.py", "review", "--data-dir", $dataDir)
    Write-Host "`nSynthetic demo review: $(Join-Path $dataDir 'review_log.csv')" -ForegroundColor Yellow
    Write-Host "Add the three real CSVs to data\competition and run this script again for competition data." -ForegroundColor Yellow
} else {
    $missing = @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $dataDir $_)) })
    throw "data\competition is incomplete. Missing: $($missing -join ', '). Add all three files, then rerun this script."
}
