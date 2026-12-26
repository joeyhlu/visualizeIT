@echo off
setlocal
title VisualizeIT Phone Camera
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not exist "%PY%" set "PY=python"
echo Close this window to stop the phone page.
"%PY%" -c "import cryptography, segno, numpy, PIL" 2>nul || "%PY%" -m pip install --quiet cryptography segno numpy pillow
"%PY%" scripts\run_phone.py %*
if errorlevel 1 (
    echo The phone page could not start. See "Phone camera" in README.md.
    if "%~1"=="" pause
    exit /b 1
)
