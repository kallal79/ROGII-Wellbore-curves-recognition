# Runs everything except the final submit:
#   sign-in check (opens the browser for Kaggle login when needed) -> tests
#   -> push solution.py to Kaggle as a private notebook (Internet off, competition data attached)
#   -> wait for the run -> download submission.csv + log -> check format -> show hold-out scores.
# Then review outputs\kaggle_run and run .\submit.ps1 yourself.
param(
    [string]$Slug = "casmi26-mass-search",
    [int]$TimeoutMinutes = 540
)
# "Continue": Windows PowerShell 5.1 turns native stderr into terminating errors under "Stop".
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$kaggle = Join-Path $PSScriptRoot ".venv\Scripts\kaggle.exe"
$comp = "enveda-CASMI26-molecule-id-mass-spectra"

function Get-KaggleUser {
    $out = & $py -I -c "from kaggle.api.kaggle_api_extended import KaggleApi as K; a=K(); a.authenticate(); print('USER=' + (a.get_config_value('username') or ''))" 2>$null
    $line = $out | Where-Object { $_ -like "USER=*" } | Select-Object -Last 1
    if ($line) { return $line.Substring(5) }
    return ""
}

# 1. signed in? (browser login, access_token, KAGGLE_API_TOKEN or kaggle.json all work)
$User = Get-KaggleUser
if (-not $User) {
    Write-Host "Not signed in to Kaggle. Opening your browser - sign in there and approve access." -ForegroundColor Yellow
    & $kaggle auth login
    $User = Get-KaggleUser
}
if (-not $User) { Write-Host "Kaggle sign-in failed; nothing was pushed." -ForegroundColor Red; exit 1 }
Write-Host "Signed in to Kaggle as $User" -ForegroundColor Green
$ref = "$User/$Slug"

# 2. tests
Write-Host "== tests" -ForegroundColor Cyan
& $py -m pytest tests -q -p no:cacheprovider
if ($LASTEXITCODE -ne 0) { Write-Host "Tests failed; nothing was pushed." -ForegroundColor Red; exit 1 }

# 3. build and push the notebook
Write-Host "== pushing notebook $ref" -ForegroundColor Cyan
$kdir = Join-Path $PSScriptRoot "kaggle_kernel"
New-Item -ItemType Directory -Force $kdir | Out-Null
& $py -I -c @"
import json, sys
src = open(sys.argv[1], encoding='utf-8').read()
nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                 'source': src.splitlines(keepends=True)}],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(sys.argv[2], 'w', encoding='utf-8'), indent=1)
"@ (Join-Path $PSScriptRoot "solution.py") (Join-Path $kdir "$Slug.ipynb")
if ($LASTEXITCODE -ne 0) { Write-Host "Could not build the notebook." -ForegroundColor Red; exit 1 }
$meta = [ordered]@{
    id = $ref; title = $Slug; code_file = "$Slug.ipynb"; language = "python"; kernel_type = "notebook"
    is_private = $true; enable_gpu = $false; enable_internet = $false
    competition_sources = @($comp); dataset_sources = @("metric/rdkit-2026-3-3-wheel"); kernel_sources = @()
}
$meta | ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $kdir "kernel-metadata.json")
$push = & $kaggle kernels push -p $kdir 2>&1 | Out-String
Write-Host $push
if ($push -notmatch "version (\d+)") { Write-Host "Push failed (see message above)." -ForegroundColor Red; exit 1 }
$version = $Matches[1]
New-Item -ItemType Directory -Force outputs | Out-Null
"$ref $version" | Set-Content -Encoding ascii outputs\kernel_version.txt

# 4. wait for the Kaggle run
Write-Host "== waiting for Kaggle run (version $version): https://www.kaggle.com/code/$ref" -ForegroundColor Cyan
$deadline = (Get-Date).AddMinutes($TimeoutMinutes)
do {
    Start-Sleep -Seconds 60
    $status = & $kaggle kernels status $ref 2>&1 | Out-String
    Write-Host ("{0:HH:mm} {1}" -f (Get-Date), $status.Trim())
} until ($status -match "(?i)complete|error|cancel" -or (Get-Date) -gt $deadline)

# 5. download output + log (also on failure, so the log can be read)
$out = Join-Path $PSScriptRoot "outputs\kaggle_run"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $out | Out-Null
& $kaggle kernels output $ref -p $out 2>&1 | Out-Null
$log = Get-ChildItem $out -Filter *.log | Select-Object -First 1
if ($log) {
    Select-String -Path $log.FullName -Pattern "library:|hold-out|validation took|test:|ranked .* molecules|wrote|Error|Traceback" |
        ForEach-Object { $_.Line } | Select-Object -Last 25
}
if ($status -notmatch "(?i)complete") { Write-Host "Run did not complete: $($status.Trim())" -ForegroundColor Red; exit 1 }
$sub = Join-Path $out "submission.csv"
if (-not (Test-Path $sub)) { Write-Host "No submission.csv in the notebook output." -ForegroundColor Red; exit 1 }
& $py solution.py --check $sub
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host "`nReady. Review $sub and https://www.kaggle.com/code/$ref , then run .\submit.ps1" -ForegroundColor Green
