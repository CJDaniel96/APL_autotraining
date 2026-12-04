@echo off
call "%~dp0nonchiprc\01_Collect_OK.bat" %*
exit /b %ERRORLEVEL%
