@echo off
call "%~dp0_Run.bat" receiver --once %*
exit /b %ERRORLEVEL%
