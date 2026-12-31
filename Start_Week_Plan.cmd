@echo off
setlocal
title Mispronunciation - explicitly shortened comparison
cd /d "%~dp0"
set "TRAIN_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%TRAIN_PY%" set "TRAIN_PY=C:\Users\USER\Documents\Codex\2026-12-19\new-chat-2\work\mispronunciation-phase3\.venv\Scripts\python.exe"
if not exist "%TRAIN_PY%" (
  echo Python environment missing. See README.md for setup.
  pause
  exit /b 1
)
echo This plan trains TTS to 25000 updates per condition, not the paper's 300000.
echo Its results must be reported as a shortened experiment.
"%TRAIN_PY%" -X utf8 -u -B week_plan.py
pause
