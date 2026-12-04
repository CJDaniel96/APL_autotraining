"""Generate Windows entrypoints; does not execute them or register tasks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = {
    '00_Check_Deployment.bat': 'check',
    '01_Train_Initial.bat': 'bootstrap',
    '10_Start_Receiver.bat': 'receiver',
    '11_Receive_Once.bat': 'receiver --once',
    '20_Start_Worker.bat': 'worker',
    '21_Run_Inference_Once.bat': 'infer',
    '22_Run_Update_Once.bat': 'update',
    '23_Request_Background_Update.bat': 'request-update',
    '25_Start_Updater.bat': 'updater',
    '30_Daily_Report.bat': 'report',
    '40_Add_Product.bat': 'add-product',
    '99_Verify_Original_V9.bat': 'verify-source',
}

CHECK_LAUNCHER = r'''@echo off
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
'''


def main():
    folder = ROOT / 'launchers'
    common = '''@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined KS_V9_PYTHON set "KS_V9_PYTHON=D:\\Anaconda3\\envs\\subspacead\\python.exe"
if not exist "%KS_V9_PYTHON%" (
  echo ERROR: Python missing. Set KS_V9_PYTHON to the deployment Python executable.
  exit /b 2
)
pushd "%~dp0.."
if errorlevel 1 exit /b 2
if not exist "runtime\\temp" mkdir "runtime\\temp"
if not exist "runtime\\cache" mkdir "runtime\\cache"
set "TEMP=%CD%\\runtime\\temp"
set "TMP=%CD%\\runtime\\temp"
set "HF_HOME=%CD%\\runtime\\cache\\huggingface"
set "TORCH_HOME=%CD%\\runtime\\cache\\torch"
set "MPLCONFIGDIR=%CD%\\runtime\\cache\\matplotlib"
"%KS_V9_PYTHON%" -B -u -X utf8 "%CD%\\deployment\\live.py" %*
set "_KS_EXIT=%ERRORLEVEL%"
popd
exit /b %_KS_EXIT%
'''
    (folder / '_Run.bat').write_bytes(common.replace('\n', '\r\n').encode('ascii'))
    for name, command in LAUNCHERS.items():
        value = f'@echo off\ncall "%~dp0_Run.bat" {command} %*\nexit /b %ERRORLEVEL%\n'
        if name == '00_Check_Deployment.bat':
            value = CHECK_LAUNCHER
        elif name == '01_Train_Initial.bat':
            value = ('@echo off\nsetlocal\nif "%~1"=="" goto interactive\n'
                     'call "%~dp0_Run.bat" bootstrap %*\nexit /b %ERRORLEVEL%\n'
                     ':interactive\ncall "%~dp0_Run.bat" bootstrap --interactive\n'
                     'set "_KS_INITIAL_EXIT=%ERRORLEVEL%"\npause\nexit /b %_KS_INITIAL_EXIT%\n')
        (folder / name).write_bytes(value.replace('\n', '\r\n').encode('ascii'))
    print(f'Created {len(LAUNCHERS)} BAT entrypoints and one shared launcher')

if __name__ == '__main__':
    main()
