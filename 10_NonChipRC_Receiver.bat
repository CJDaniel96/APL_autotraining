@echo off
call "%~dp0nonchiprc\10_Production_Receiver.bat" %*
exit /b %ERRORLEVEL%
