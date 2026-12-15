# Fitcheck - train the outfit compatibility model on Windows.
#
# Run from a copy of the fitcheck repo:
#   powershell -ExecutionPolicy Bypass -File training\train_windows.ps1
#
# What it does:
#   1. finds Python 3.10+ (TF wheels target 3.10+; tells you how to install if missing)
#   2. creates .venv and installs requirements.txt
#   3. runs training\train_local.py - batched, resumable (cache/), exports
#      models\compat.keras. The HF token is prompted for by the trainer
#      (the dataset is gated: request access on huggingface.co first, or set HF_TOKEN).
#
# CPU-only is fine (~1-2 h for 261k items with batching); an NVIDIA GPU with
# CUDA/cuDNN set up is used automatically. Interrupted? Re-run - it resumes.

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONUNBUFFERED = "1"

Write-Host "Fitcheck trainer - looking for Python 3.10+ ..."

$pyExe = $null
$pyExtra = @()
foreach ($cand in @("py -3.12", "py -3.11", "py -3", "python")) {
    $tokens = $cand -split " "
    $exe = $tokens[0]
    $extra = @()
    if ($tokens.Count -gt 1) { $extra = @($tokens[1]) }
    try {
        $ver = & $exe @extra -c "import sys; print(sys.version_info[0] * 10 + sys.version_info[1])" 2>$null
        if ($LASTEXITCODE -eq 0 -and [int]$ver -ge 310) {
            $pyExe = $exe
            $pyExtra = $extra
            break
        }
    } catch {
        # command not found or failed - try the next candidate
    }
}

if (-not $pyExe) {
    Write-Host ""
    Write-Host "No Python 3.10+ found. Install one, then re-run this script:"
    Write-Host "  winget install Python.Python.3.12"
    exit 1
}

Write-Host "Using: $($pyExe) $($pyExtra -join ' ')"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv (first run) ..."
    & $pyExe @pyExtra -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "venv creation failed"; exit 1 }
}

$venvPy = ".venv\Scripts\python.exe"

Write-Host "Installing dependencies (first run takes a few minutes) ..."
& $venvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Write-Host "pip upgrade failed"; exit 1 }
& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "dependency install failed"; exit 1 }

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "NVIDIA GPU detected - TensorFlow will use it if CUDA/cuDNN are set up."
} else {
    Write-Host "No NVIDIA GPU - running on CPU (batching keeps this practical: ~1-2 h)."
}

Write-Host "Training ... (interrupted? re-run this script - it resumes from cache\)"
& $venvPy "training/train_local.py"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Training did not finish - see the output above. Re-run to resume."
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Done. Copy models\compat.keras to your Mac's fitcheck\models\compat.keras"