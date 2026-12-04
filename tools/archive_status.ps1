param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ForwardArgs)
$ErrorActionPreference = 'Stop'
$bundleRoot = Split-Path -Parent $PSScriptRoot
$settings = Get-Content -LiteralPath (Join-Path $bundleRoot 'nonchiprc\config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
& $settings.python -B -X utf8 (Join-Path $PSScriptRoot 'archive_status.py') @ForwardArgs
exit $LASTEXITCODE
