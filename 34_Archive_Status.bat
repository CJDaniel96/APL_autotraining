@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\archive_status.ps1" %*
set "ARCHIVE_STATUS_EXIT=%ERRORLEVEL%"
pause
exit /b %ARCHIVE_STATUS_EXIT%
