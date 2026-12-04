@echo off
call "%~dp0nonchiprc\00_Production_Check.bat" %*
if errorlevel 1 exit /b %ERRORLEVEL%
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\chiprc_entry.ps1" -Check
set "BUNDLE_CHECK_EXIT=%ERRORLEVEL%"
pause
exit /b %BUNDLE_CHECK_EXIT%
