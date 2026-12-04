param([Parameter(Mandatory=$true,Position=0)][string]$Action,[Parameter(ValueFromRemainingArguments=$true)][string[]]$ForwardArgs)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$settings = Get-Content -LiteralPath (Join-Path $root 'config\deployment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
& $settings.python -B -u -X utf8 (Join-Path $root 'tools\manual_review_entry.py') $Action @ForwardArgs
exit $LASTEXITCODE
