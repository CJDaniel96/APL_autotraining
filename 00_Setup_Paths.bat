@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\configure_site.ps1" %*
set "APL_SITE_EXIT=%ERRORLEVEL%"
pause
exit /b %APL_SITE_EXIT%
