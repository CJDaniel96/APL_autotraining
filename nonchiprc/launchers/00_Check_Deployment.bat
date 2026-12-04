@echo off
setlocal
chcp 65001 >nul
set "_KS_CHECK_LOG=%~dp0..\reports\00_Check_Deployment_latest.log"
if not exist "%~dp0..\reports" mkdir "%~dp0..\reports"
echo Running deployment check...
call "%~dp0_Run.bat" check %* >"%_KS_CHECK_LOG%" 2>&1
set "_KS_CHECK_EXIT=%ERRORLEVEL%"
>>"%_KS_CHECK_LOG%" echo.
>>"%_KS_CHECK_LOG%" echo Exit code: %_KS_CHECK_EXIT%
type "%_KS_CHECK_LOG%"
echo.
if "%_KS_CHECK_EXIT%"=="0" (
  echo [PASS] CONFIG_VALID - deployment check passed.
) else (
  echo [FAIL] Deployment check failed. Exit code: %_KS_CHECK_EXIT%
)
echo Log: "%_KS_CHECK_LOG%"
echo.
if not defined KS_V9_NO_PAUSE pause
exit /b %_KS_CHECK_EXIT%
