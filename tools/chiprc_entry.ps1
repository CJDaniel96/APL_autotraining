param([switch]$Check)
$ErrorActionPreference = 'Stop'
$bundleRoot = Split-Path -Parent $PSScriptRoot
try {
    $runtime = Get-Content -LiteralPath (Join-Path $bundleRoot 'runtimes.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $python = [string]$runtime.chiprc_python
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "CHIPRC Python not found: $python" }
    $lineSettings = Get-Content -LiteralPath (Join-Path $bundleRoot 'nonchiprc\config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $env:YOLO_CONFIG_DIR = Join-Path ([string]$lineSettings.data_root) 'chiprc\runtime\ultralytics'
    $env:YOLO_AUTOINSTALL = 'false'
    New-Item -ItemType Directory -Path $env:YOLO_CONFIG_DIR -Force | Out-Null
    Push-Location (Join-Path $bundleRoot 'chiprc')
    try {
        if ($Check) {
            & $python -B -X utf8 (Join-Path $PSScriptRoot 'check_chiprc.py')
        } else {
            & $python -B -u -X utf8 -m aoi_service --config (Join-Path $bundleRoot 'chiprc\config.json')
        }
        $result = $LASTEXITCODE
    } finally { Pop-Location }
    exit $result
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 2
}
