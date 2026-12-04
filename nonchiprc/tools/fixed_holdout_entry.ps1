param([Parameter(ValueFromRemainingArguments=$true)][string[]]$ForwardArgs)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$settings = Get-Content -LiteralPath (Join-Path $root 'config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
& $settings.python -B -u -X utf8 (Join-Path $root 'tools\fixed_holdout_entry.py') @ForwardArgs
exit $LASTEXITCODE
