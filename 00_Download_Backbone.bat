@echo off
setlocal
where uv >nul 2>&1
if errorlevel 1 (
    echo Install uv and make it available on PATH before running this script.
    exit /b 1
)
set "APL_BUNDLE_ROOT=%~dp0"
set "PYTHONPATH=%~dp0src"
uv run --no-project --python 3.12 python -B -X utf8 -m apl_autotraining.cli.download_backbone %*
exit /b %ERRORLEVEL%
