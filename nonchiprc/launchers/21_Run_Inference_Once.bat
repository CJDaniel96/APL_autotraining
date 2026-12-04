@echo off
call "%~dp0_Run.bat" infer %*
exit /b %ERRORLEVEL%
