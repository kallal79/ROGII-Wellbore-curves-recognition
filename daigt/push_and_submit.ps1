# push the rerun when a gpu slot is free, wait for it, check the output, then submit
param([int]$MaxWaitHours = 10, [string]$Version = "")   # -Version N: already pushed, skip step 1
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$k = "C:\Users\USER\OneDrive\Desktop\3RAM\casmi26\.venv\Scripts\kaggle.exe"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$comp = "llm-detect-ai-generated-text"
$ref = "kallalmukherjer/daigt-2nd-place-rerun"
$deadline = (Get-Date).AddHours($MaxWaitHours)

# 1. push, retrying while both gpu slots are taken
if ($Version) {
    $version = $Version
} else {
    do {
        $push = & $k kernels push -p kernel 2>&1 | Out-String
        if ($push -match "version (\d+)") { break }
        Write-Host ("{0:HH:mm} push not accepted yet: {1}" -f (Get-Date), $push.Trim())
        Start-Sleep -Seconds 180
    } until ((Get-Date) -gt $deadline)
    if ($push -notmatch "version (\d+)") { Write-Host "gave up pushing"; exit 1 }
    $version = $Matches[1]
    Write-Host ("{0:HH:mm} pushed version {1}" -f (Get-Date), $version)
}

# 2. wait for the commit run
do {
    Start-Sleep -Seconds 120
    $st = & $k kernels status $ref 2>&1 | Out-String
} until ($st -match "(?i)complete|error|cancel" -or (Get-Date) -gt $deadline)
Write-Host ("{0:HH:mm} {1}" -f (Get-Date), $st.Trim())
if ($st -notmatch "(?i)complete") { exit 1 }

# 3. check the output file
$out = Join-Path $PSScriptRoot "outputs"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $out | Out-Null
& $k kernels output $ref -p $out 2>&1 | Out-Null
$sub = Join-Path $out "submission.csv"
& $py -I -c @"
import sys, numpy as np, pandas as pd
sub = pd.read_csv(sys.argv[1]); test = pd.read_csv(sys.argv[2])
assert list(sub.columns) == ['id', 'generated'], list(sub.columns)
assert len(sub) == len(test) and set(sub['id']) == set(test['id']), 'ids differ from test_essays.csv'
assert sub['id'].is_unique and np.isfinite(sub['generated']).all(), 'bad values'
print('submission.csv OK:', len(sub), 'rows')
"@ $sub (Join-Path $PSScriptRoot "data\comp\test_essays.csv")
if ($LASTEXITCODE -ne 0) { Write-Host "output check failed, not submitting"; exit 1 }

# 4. submit (approved by the user)
& $k competitions submit $comp -k $ref -v $version -f submission.csv -m "rerun of the 2nd place solution (deberta x6 + tfidf ensemble)" 2>&1 | Out-String
& $k competitions submissions $comp 2>&1 | Select-Object -First 4 | Out-String -Width 200
