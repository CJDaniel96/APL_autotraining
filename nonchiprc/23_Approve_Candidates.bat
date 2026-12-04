@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\production_entry.ps1" control %*
set "KS_CONTROL_EXIT=%ERRORLEVEL%"
if not "%KS_CONTROL_EXIT%"=="0" pause
exit /b %KS_CONTROL_EXIT%
