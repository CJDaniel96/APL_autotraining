@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\tri_entry.ps1" %*
set "TRI_INTEGRATION_EXIT=%ERRORLEVEL%"
pause
exit /b %TRI_INTEGRATION_EXIT%
