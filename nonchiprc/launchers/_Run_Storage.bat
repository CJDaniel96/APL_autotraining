@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined KS_V9_PYTHON (
  echo ERROR: Start from a Production BAT in the deployment root.
  exit /b 2
)
pushd "%~dp0.."
if errorlevel 1 exit /b 2
"%KS_V9_PYTHON%" -B -u -X utf8 -m apl_autotraining.storage.storage_tools %*
set "_KS_EXIT=%ERRORLEVEL%"
popd
exit /b %_KS_EXIT%
