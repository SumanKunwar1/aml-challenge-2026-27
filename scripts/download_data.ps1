# Downloads and extracts the competition data into data/raw.
# Prerequisites (one-time):
#   1. Join the competition and accept the rules on kaggle.com (otherwise you get 403).
#   2. Kaggle -> Settings -> API -> "Generate New Token", save it to %USERPROFILE%\.kaggle\access_token
#      (or the legacy kaggle.json in the same folder).
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$raw  = Join-Path $root "data\raw"
New-Item -ItemType Directory -Force $raw | Out-Null

& (Join-Path $root ".venv\Scripts\kaggle.exe") competitions download -c aml-challenge-2026-27 -p $raw
if ($LASTEXITCODE -ne 0) { throw "kaggle download failed (joined the competition? token in ~/.kaggle?)" }

# Extract the outer archive, then participant_data.zip if it is nested inside.
Get-ChildItem $raw -Filter *.zip | ForEach-Object { Expand-Archive $_.FullName -DestinationPath $raw -Force; Remove-Item $_.FullName }
Get-ChildItem $raw -Recurse -Filter participant_data.zip | ForEach-Object { Expand-Archive $_.FullName -DestinationPath $_.DirectoryName -Force; Remove-Item $_.FullName }

$train = Get-ChildItem $raw -Recurse -Filter train.csv | Select-Object -First 1
if (-not $train) { throw "train.csv not found after extraction" }
"Data ready at $($train.DirectoryName)"
"train images: $((Get-ChildItem (Join-Path $train.DirectoryName 'images\train') -Filter *.jp*g).Count)  (expected 517)"
"test images:  $((Get-ChildItem (Join-Path $train.DirectoryName 'images\test')  -Filter *.jp*g).Count)  (expected 129)"
