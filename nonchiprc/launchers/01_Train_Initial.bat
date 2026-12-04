@echo off
setlocal
if "%~1"=="" goto interactive
call "%~dp0_Run.bat" bootstrap %*
exit /b %ERRORLEVEL%
:interactive
call "%~dp0_Run.bat" bootstrap --interactive
set "_KS_INITIAL_EXIT=%ERRORLEVEL%"
pause
exit /b %_KS_INITIAL_EXIT%
