@echo off
setlocal
cd /d "%~dp0"

echo [1/2] Training 4711-158327-31T-AI
python auto_train_multimodel_fast.py --config "configs\4711-158327-31T-AI.json" --continue-on-error
if errorlevel 1 exit /b %errorlevel%

echo [2/2] Training product1
python auto_train_multimodel_fast.py --config "configs\product1.json" --continue-on-error
exit /b %errorlevel%
