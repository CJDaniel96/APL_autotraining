@echo off
where uv >nul 2>&1
if errorlevel 1 (
    echo Install uv and make it available on PATH before running this script.
    exit /b 1
)
uv run --no-project --python 3.12 python -B -X utf8 "%~dp0tools\download_backbone.py" %*
exit /b %ERRORLEVEL%
