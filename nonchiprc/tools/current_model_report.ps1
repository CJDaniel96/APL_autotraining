param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ForwardArgs)
$ErrorActionPreference = 'Stop'
$programRoot = Split-Path -Parent $PSScriptRoot
try {
    $settings = Get-Content -LiteralPath (Join-Path $programRoot 'config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $python = [string]$settings.python
    $dataRoot = [string]$settings.data_root
    if (-not [IO.Path]::IsPathRooted($python) -or -not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Set an existing absolute python.exe in config\deployment.json.'
    }
    if (-not [IO.Path]::IsPathRooted($dataRoot)) {
        throw 'Set the existing deployment data_root in config\deployment.json.'
    }
    $engineRoot = Join-Path $dataRoot 'engine'
    if (-not (Test-Path -LiteralPath (Join-Path $engineRoot 'config\deployment.json') -PathType Leaf)) {
        throw 'The selected data_root has no initialized deployment engine. Check data_root; 32 never creates production state.'
    }
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    Write-Host "[32] Data: $engineRoot"
    $script = Join-Path $programRoot 'deployment\current_model_evaluation.py'
    if ($ForwardArgs.Count -eq 0) {
        & $python -B -u -X utf8 $script --root $engineRoot --interactive
    } else {
        & $python -B -u -X utf8 $script --root $engineRoot @ForwardArgs
    }
    exit $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine("Current-model evaluation failed: $($_.Exception.Message)")
    exit 2
}
