@echo off
call "%~dp0_Run.bat" verify-source %*
exit /b %ERRORLEVEL%
