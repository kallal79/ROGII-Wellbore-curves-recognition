# wait for a free gpu slot, push the 77-arms fork, wait for its commit run, check it, submit
param([string]$Dir = "fork_77arms", [string]$WaitFor = "kallalmukherjer/daigt-2nd-place-rerun", [int]$MaxWaitHours = 12)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$k = Join-Path $PSScriptRoot ".venv\Scripts\kaggle.exe"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$comp = "enveda-CASMI26-molecule-id-mass-spectra"
$ref = (Get-Content (Join-Path $Dir "kernel-metadata.json") -Raw | ConvertFrom-Json).id
$deadline = (Get-Date).AddHours($MaxWaitHours)
function Say($msg) { Write-Host ("{0:HH:mm} {1}" -f (Get-Date), $msg) }

# 1. let the other gpu job finish first
if ($WaitFor) {
    do { Start-Sleep -Seconds 120; $st = & $k kernels status $WaitFor 2>&1 | Out-String } until ($st -match "(?i)complete|error|cancel" -or (Get-Date) -gt $deadline)
    Say "slot holder: $($st.Trim())"
}

# 2. push (retry while slots are full)
do {
    $push = & $k kernels push -p $Dir 2>&1 | Out-String
    if ($push -match "version (\d+)") { break }
    Say "push not accepted yet: $($push.Trim())"
    Start-Sleep -Seconds 180
} until ((Get-Date) -gt $deadline)
if ($push -notmatch "version (\d+)") { Say "gave up pushing"; exit 1 }
$version = $Matches[1]
Say "pushed $ref version $version"

# 3. wait for the commit (smoke) run
do { Start-Sleep -Seconds 120; $st = & $k kernels status $ref 2>&1 | Out-String } until ($st -match "(?i)complete|error|cancel" -or (Get-Date) -gt $deadline)
Say $st.Trim()

# 4. fetch output + log, check the file
$out = Join-Path $PSScriptRoot ("outputs\" + ($ref -split "/")[1])
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $out | Out-Null
& $k kernels output $ref -p $out 2>&1 | Out-Null
Get-ChildItem $out -Filter *.log | ForEach-Object {
    Get-Content $_.FullName | Where-Object { $_.Length -lt 400 -and $_ -match "Traceback|Error|error|v80 tier|wrote|submission" } | Select-Object -Last 15
}
if ($st -notmatch "(?i)complete") { Say "run did not complete, not submitting"; exit 1 }
$sub = Join-Path $out "submission.csv"
if (-not (Test-Path $sub)) { Say "no submission.csv, not submitting"; exit 1 }
& $py solution.py --check $sub --data data\raw
if ($LASTEXITCODE -ne 0) { Say "submission.csv failed the format check, not submitting"; exit 1 }

# 5. submit (approved by the user)
& $k competitions submit $comp -k $ref -v $version -f submission.csv -m "public 0.511 pipeline (77 arms) rerun" 2>&1 | Out-String
& $k competitions submissions $comp 2>&1 | Select-Object -First 5 | Out-String -Width 220
