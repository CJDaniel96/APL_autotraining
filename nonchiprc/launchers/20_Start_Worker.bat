@echo off
call "%~dp0_Run.bat" worker %*
exit /b %ERRORLEVEL%
