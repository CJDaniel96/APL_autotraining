$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '02_Train_Initial.bat') @args
exit $LASTEXITCODE
