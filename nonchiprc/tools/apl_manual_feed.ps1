param([ValidateSet('aoi', 'rs', 'status')][string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$env:APL_BUNDLE_ROOT = Split-Path -Parent $root
$env:PYTHONPATH = Join-Path $env:APL_BUNDLE_ROOT 'src'
try {
    $settings = Get-Content -LiteralPath (Join-Path $root 'config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    & $settings.python -B -u -X utf8 -m apl_autotraining.nonchiprc.tools.apl_manual_feed $Action
    exit $LASTEXITCODE
}
catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 2
}
