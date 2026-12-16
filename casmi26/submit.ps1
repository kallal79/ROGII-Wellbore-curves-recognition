# Submits the notebook version that run_all.ps1 pushed and checked, then waits for its score.
# Run only after you reviewed outputs\kaggle_run. Limit: 5 submissions per day.
param([string]$Message = "neutral-mass retrieval + cosine/entropy rerank")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$kaggle = Join-Path $PSScriptRoot ".venv\Scripts\kaggle.exe"
$comp = "enveda-CASMI26-molecule-id-mass-spectra"
if (-not (Test-Path outputs\kernel_version.txt)) { Write-Host "Run .\run_all.ps1 first." -ForegroundColor Yellow; exit 1 }
$ref, $version = (Get-Content outputs\kernel_version.txt -Raw).Trim() -split " "
Write-Host "Submitting $ref version $version (Kaggle re-runs it on the hidden test set; this can take hours)..."
& $kaggle competitions submit $comp -k $ref -v $version -f submission.csv -m $Message --wait
if ($LASTEXITCODE -ne 0) { Write-Host "Submit failed (see message above)." -ForegroundColor Red; exit 1 }
& $kaggle competitions submissions $comp 2>&1 | Select-Object -First 6
