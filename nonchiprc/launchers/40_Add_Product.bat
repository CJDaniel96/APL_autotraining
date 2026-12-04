@echo off
call "%~dp0_Run.bat" add-product %*
exit /b %ERRORLEVEL%
