@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\manual_review_entry.ps1" status %*
pause
