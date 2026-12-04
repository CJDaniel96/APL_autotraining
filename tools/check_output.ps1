$ErrorActionPreference = 'Stop'
$bundleRoot = Split-Path -Parent $PSScriptRoot
$settings = Get-Content -LiteralPath (Join-Path $bundleRoot 'nonchiprc\config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
& $settings.python -B -X utf8 (Join-Path $PSScriptRoot 'check_output.py')
exit $LASTEXITCODE
