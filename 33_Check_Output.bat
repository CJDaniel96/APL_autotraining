@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\check_output.ps1"
set "OUTPUT_CHECK_EXIT=%ERRORLEVEL%"
pause
exit /b %OUTPUT_CHECK_EXIT%
