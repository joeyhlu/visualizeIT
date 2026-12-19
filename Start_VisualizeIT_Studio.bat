@echo off
setlocal
title VisualizeIT AR Studio
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not exist "%PY%" set "PY=python"
echo Close this window to stop the server.
"%PY%" scripts\run_studio_web.py %*
if errorlevel 1 (
    echo Studio could not start. See the AR Studio setup in README.md.
    if "%~1"=="" pause
    exit /b 1
)
