@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\fixed_holdout_entry.ps1" %*
set "FIXED_TEST_EXIT=%ERRORLEVEL%"
pause
exit /b %FIXED_TEST_EXIT%
