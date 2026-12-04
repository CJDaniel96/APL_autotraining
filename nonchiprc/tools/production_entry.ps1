param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('check', 'initial', 'cutover', 'receiver', 'worker', 'updater', 'report', 'control')]
    [string]$Entry,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$configuration = Join-Path $root 'config\deployment.json'

try {
    $settings = Get-Content -LiteralPath $configuration -Raw -Encoding UTF8 | ConvertFrom-Json
    $python = [string]$settings.python
    if ([string]::IsNullOrWhiteSpace($python) -or -not [IO.Path]::IsPathRooted($python)) {
        throw 'config\deployment.json: python must be an absolute path to python.exe.'
    }
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python executable not found: $python"
    }
    $env:KS_V9_PYTHON = $python

    if ($env:KS_V9_DATA_MIRROR -ne '1') {
        $bootstrap = Join-Path $root 'tools\data_root_bootstrap.py'
        & $python -B -u -X utf8 $bootstrap $root $Entry @ForwardArgs
        exit $LASTEXITCODE
    }

    if ($Entry -eq 'receiver' -or $Entry -eq 'cutover') {
        $cutover = Join-Path $root 'tools\production_cutover.py'
        if ($Entry -eq 'cutover') {
            & $python -B -u -X utf8 $cutover @ForwardArgs
            exit $LASTEXITCODE
        }
        & $python -B -u -X utf8 $cutover
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    if ($Entry -eq 'control') {
        & $python -B -u -X utf8 (Join-Path $root 'deployment\operator_console.py') --root $root @ForwardArgs
        exit $LASTEXITCODE
    }

    $launchers = @{
        check = '00_Check_Deployment.bat'
        initial = '01_Train_Initial.bat'
        receiver = '10_Start_Receiver.bat'
        worker = '20_Start_Worker.bat'
        updater = '25_Start_Updater.bat'
        report = '31_Evaluate_XML_RS.bat'
    }
    $launcher = Join-Path (Join-Path $root 'launchers') $launchers[$Entry]
    & $launcher @ForwardArgs
    exit $LASTEXITCODE
}
catch {
    [Console]::Error.WriteLine("Deployment startup failed: $($_.Exception.Message)")
    exit 2
}
