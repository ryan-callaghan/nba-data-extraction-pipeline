$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPath = Join-Path $projectRoot ".venv"
$pythonExe = Join-Path $venvPath "Scripts\python.exe"
$pipExe = Join-Path $venvPath "Scripts\pip.exe"
$requirementsPath = Join-Path $projectRoot "requirements.txt"

if (-not (Test-Path $venvPath)) {
    Write-Host "Creating virtual environment at $venvPath"
    python -m venv $venvPath
}

if (-not (Test-Path $pythonExe)) {
    throw "Virtual environment Python was not found at $pythonExe"
}

Write-Host "Upgrading pip in .venv"
& $pythonExe -m pip install --upgrade pip

Write-Host "Installing core data-science packages into .venv"
& $pipExe install numpy pandas scikit-learn

if (Test-Path $requirementsPath) {
    Write-Host "Installing project requirements from $requirementsPath"
    & $pipExe install -r $requirementsPath
}

Write-Host ""
Write-Host "Virtual environment is ready."
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"
Write-Host "Or run directly with: .\.venv\Scripts\python.exe src\models\train_week4_baselines.py"
