@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\manual_review_entry.ps1" import %*
set "MANUAL_EXIT=%ERRORLEVEL%"
pause
exit /b %MANUAL_EXIT%
