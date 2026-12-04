@echo off
call "%~dp0_Run_Storage.bat" cleanup %*
set "_KS_EXIT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %_KS_EXIT%
