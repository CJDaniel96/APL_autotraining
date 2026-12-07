param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ForwardArgs)
$ErrorActionPreference = 'Stop'
$bundleRoot = Split-Path -Parent $PSScriptRoot
$env:APL_BUNDLE_ROOT = $bundleRoot
$env:PYTHONPATH = Join-Path $bundleRoot 'src'
$settings = Get-Content -LiteralPath (Join-Path $bundleRoot 'nonchiprc\config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
& $settings.python -B -X utf8 -m apl_autotraining.cli.archive_status @ForwardArgs
exit $LASTEXITCODE
