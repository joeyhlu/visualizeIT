@echo off
title VisualizeIT AR Studio
cd /d "%~dp0"
set "PYTHONPATH=%~dp0"
set "PY=C:\Users\Achita\AppData\Local\Programs\Python\Python310\python.exe"
if not exist "%PY%" set "PY=python"
echo Starting VisualizeIT AR Studio at http://127.0.0.1:8765/ ...
echo Close this window to stop the server.
"%PY%" scripts\run_studio_web.py --host 127.0.0.1 --port 8765
pause
