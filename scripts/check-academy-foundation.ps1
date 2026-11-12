# Run against the checked-out PR revision. No cloud spend or protected examination.
# Uses Python/PyTorch already installed locally. Writes logs only under ignored output/.
param([string]$OutputRoot = "output")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
New-Item -ItemType Directory -Force $OutputRoot | Out-Null
$run = Join-Path $OutputRoot "foundation-p0-$stamp"
$source = Join-Path $OutputRoot "foundation-source-$stamp.txt"
git rev-parse HEAD | Tee-Object -FilePath $source
if ($LASTEXITCODE -ne 0) { throw "Git source revision lookup failed" }

py -m pytest -q 2>&1 | Tee-Object -FilePath (Join-Path $OutputRoot "foundation-tests-$stamp.txt")
if ($LASTEXITCODE -ne 0) { throw "Repository tests failed; no training executed" }

py -m mentra academy-plan 2>&1 |
  Tee-Object -FilePath (Join-Path $OutputRoot "foundation-plan-$stamp.json")
if ($LASTEXITCODE -ne 0) { throw "Prerequisite plan failed" }

py -m mentra academy-foundation-train `
  --train-file datasets/academy/foundation/k0_p0_train.jsonl `
  --val-file datasets/academy/foundation/k0_p0_validation.jsonl `
  --output-dir $run `
  --steps 100 --eval-every 20 --batch-size 8 `
  --d-model 32 --n-heads 4 --n-layers 1 --context-size 16 --device cpu `
  2>&1 | Tee-Object -FilePath (Join-Path $OutputRoot "foundation-train-$stamp.txt")
if ($LASTEXITCODE -ne 0) { throw "Native foundation training failed" }

 $checkpoint = Join-Path $run "candidate.pt"
py -m mentra academy-foundation-evaluate `
  --checkpoint $checkpoint `
  --data-file datasets/academy/foundation/k0_p0_diagnostic.jsonl `
  --split diagnostic `
  2>&1 | Tee-Object -FilePath (Join-Path $run "foundation-diagnostic.json")
if ($LASTEXITCODE -ne 0) { throw "Independent public diagnostic failed" }

Write-Host "Foundation engineering test complete. Reports saved in: $run"
Write-Host "This P0 copy lesson is not an alphabet or general pattern-learning exam."
