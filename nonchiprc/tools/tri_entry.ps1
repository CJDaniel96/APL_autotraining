param([switch]$Once)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
try {
    $settings = Get-Content -LiteralPath (Join-Path $root 'config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $arguments = @('-B','-u','-X','utf8',(Join-Path $root 'deployment\tri_integration.py'),'--root',$root)
    if ($Once) { $arguments += '--once' }
    & $settings.python @arguments
    exit $LASTEXITCODE
}
catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 2
}
