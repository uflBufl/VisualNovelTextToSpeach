@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto build
if not exist "native\audio-worker\target\release\vntts-audio-worker.exe" goto build
if exist "native\capture-worker\windows\target\release\vntts-capture-worker.exe" goto check

:build
uv run --no-project python scripts\build.py || goto failed

:check
".venv\Scripts\python.exe" -m scripts.windows_recovery_check || goto failed
popd
timeout /t 5 >nul 2>nul
exit /b 0

:failed
popd
timeout /t 15 >nul 2>nul
exit /b 1
