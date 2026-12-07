@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined KS_V9_PYTHON (
  echo ERROR: Run tools\production_entry.ps1 report from the nonchiprc folder.
  exit /b 2
)
if not exist "%KS_V9_PYTHON%" (
  echo ERROR: Python missing. Set KS_V9_PYTHON to the deployment Python executable.
  pause
  exit /b 2
)
if "%~1"=="" (
  "%KS_V9_PYTHON%" -B -u -X utf8 -m apl_autotraining.nonchiprc.review.offline_xml_rs_report --interactive
) else (
  "%KS_V9_PYTHON%" -B -u -X utf8 -m apl_autotraining.nonchiprc.review.offline_xml_rs_report %*
)
set "_KS_EXIT=%ERRORLEVEL%"
echo.
if "%_KS_EXIT%"=="0" (
  echo [PASS] Report created. Open the report.html path shown above.
) else (
  echo [FAIL] Report was not created. Exit code: %_KS_EXIT%
)
if "%~1"=="" pause
exit /b %_KS_EXIT%
