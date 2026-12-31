@echo off
setlocal
title Mispronunciation replication training
cd /d "%~dp0"
set "TRAIN_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%TRAIN_PY%" set "TRAIN_PY=C:\Users\USER\Documents\Codex\2026-12-19\new-chat-2\work\mispronunciation-phase3\.venv\Scripts\python.exe"
if not exist "%TRAIN_PY%" (
  echo Python environment missing. See README.md for setup.
  pause
  exit /b 1
)
"%TRAIN_PY%" -X utf8 -u -B start_training.py all
pause
