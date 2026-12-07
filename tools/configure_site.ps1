$ErrorActionPreference = 'Stop'
$bundle = Split-Path -Parent $PSScriptRoot
$env:APL_BUNDLE_ROOT = $bundle
$env:PYTHONPATH = Join-Path $bundle 'src'
$site = Get-Content -LiteralPath (Join-Path $bundle 'deployment_site.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$python = [string]$site.python
if (-not [IO.Path]::IsPathRooted($python)) { $python = Join-Path $bundle $python }
if (-not (Test-Path -LiteralPath $python) -and (Test-Path -LiteralPath (Join-Path $bundle '.venv\python.exe'))) {
    $python = Join-Path $bundle '.venv\python.exe'
}
if (-not (Test-Path -LiteralPath $python)) { throw 'Install the environment first, or set deployment_site.json python to the shared Python executable.' }
& $python -B -X utf8 -m apl_autotraining.cli.configure_site --python $python
exit $LASTEXITCODE
