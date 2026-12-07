param([Parameter(Mandatory=$true,Position=0)][string]$Action,[Parameter(ValueFromRemainingArguments=$true)][string[]]$ForwardArgs)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$env:APL_BUNDLE_ROOT = Split-Path -Parent $root
$env:PYTHONPATH = Join-Path $env:APL_BUNDLE_ROOT 'src'
$settings = Get-Content -LiteralPath (Join-Path $root 'config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
& $settings.python -B -u -X utf8 -m apl_autotraining.nonchiprc.tools.manual_review_entry $Action @ForwardArgs
exit $LASTEXITCODE
