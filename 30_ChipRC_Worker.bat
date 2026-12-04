@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\chiprc_entry.ps1" %*
set "CHIPRC_SERVICE_EXIT=%ERRORLEVEL%"
if not "%CHIPRC_SERVICE_EXIT%"=="0" pause
exit /b %CHIPRC_SERVICE_EXIT%
