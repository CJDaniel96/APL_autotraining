@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined KS_V9_PYTHON (
  echo ERROR: Start from a Production BAT in the deployment root.
  exit /b 2
)
if not exist "%KS_V9_PYTHON%" (
  echo ERROR: Python missing. Set KS_V9_PYTHON to the deployment Python executable.
  exit /b 2
)
pushd "%~dp0.."
if errorlevel 1 exit /b 2
if not exist "runtime\temp" mkdir "runtime\temp"
if not exist "runtime\cache" mkdir "runtime\cache"
set "TEMP=%CD%\runtime\temp"
set "TMP=%CD%\runtime\temp"
set "HF_HOME=%CD%\runtime\cache\huggingface"
set "TORCH_HOME=%CD%\runtime\cache\torch"
set "MPLCONFIGDIR=%CD%\runtime\cache\matplotlib"
"%KS_V9_PYTHON%" -B -u -X utf8 -m apl_autotraining.nonchiprc.deployment.live %*
set "_KS_EXIT=%ERRORLEVEL%"
popd
exit /b %_KS_EXIT%
