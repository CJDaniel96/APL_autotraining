@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\production_entry.ps1" worker %*
exit /b %ERRORLEVEL%
