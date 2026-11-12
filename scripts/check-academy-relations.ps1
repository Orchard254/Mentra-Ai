# Research-only same-weight P0 -> SAME/DIFFERENT K0.P1 native CPU trial.
# Does NOT certify mastery or unlock a later Academy lesson.
param([string]$ParentCheckpoint = "")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force output | Out-Null

if (-not $ParentCheckpoint) {
    $ParentCheckpoint = Get-ChildItem -Path "output" -Filter "foundation-p0-*" -Directory |
      Sort-Object LastWriteTime -Descending |
      ForEach-Object { Join-Path $_.FullName "candidate.pt" } |
      Where-Object { Test-Path $_ } |
      Select-Object -First 1
}
if (-not $ParentCheckpoint -or -not (Test-Path $ParentCheckpoint)) {
    throw "P0 candidate not found. Pass -ParentCheckpoint 'output\foundation-p0-...\candidate.pt'"
}
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$run = Join-Path "output" "relation-p1-$stamp"

git rev-parse HEAD | Tee-Object -FilePath "output\relation-source-$stamp.txt"
if ($LASTEXITCODE -ne 0) { throw "Could not verify Git source commit" }

py -m pytest -q 2>&1 | Tee-Object -FilePath "output\relation-tests-$stamp.txt"
if ($LASTEXITCODE -ne 0) { throw "Repository tests failed; do not train" }

py -m mentra academy-plan 2>&1 | Tee-Object -FilePath "output\relation-plan-$stamp.json"
if ($LASTEXITCODE -ne 0) { throw "Prerequisite plan failed" }

py -m mentra academy-relation-train `
  --train-file datasets/academy/foundation/k0_p1_train.jsonl `
  --val-file datasets/academy/foundation/k0_p1_validation.jsonl `
  --parent-checkpoint $ParentCheckpoint `
  --p0-diagnostic datasets/academy/foundation/k0_p0_diagnostic.jsonl `
  --output-dir $run --research-only --steps 200 --eval-every 20 `
  --batch-size 8 --device cpu `
  2>&1 | Tee-Object -FilePath "output\relation-train-$stamp.txt"
if ($LASTEXITCODE -ne 0) { throw "Native equality trial failed" }

$checkpoint = Join-Path $run "candidate.pt"
py -m mentra academy-relation-evaluate `
  --checkpoint $checkpoint `
  --data-file datasets/academy/foundation/k0_p1_diagnostic.jsonl `
  --split diagnostic `
  2>&1 | Tee-Object -FilePath (Join-Path $run "relation-diagnostic.json")
if ($LASTEXITCODE -ne 0) { throw "Read-only public diagnostic failed" }

Write-Host "Research-only P1 trial complete: $run"
Write-Host "Upload relation-tests, relation-source, relation-report.json and relation-diagnostic.json."
Write-Host "Constant-0 baseline on the public diagnostic is 22/28. Accuracy alone is misleading."
