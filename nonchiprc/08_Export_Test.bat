@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\manual_review_entry.ps1" holdout %*
set "MANUAL_REVIEW_EXIT=%ERRORLEVEL%"
pause
exit /b %MANUAL_REVIEW_EXIT%
