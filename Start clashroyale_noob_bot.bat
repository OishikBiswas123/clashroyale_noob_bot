@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python environment was not found.
  echo Please open PowerShell in this folder and run: uv sync
  pause
  exit /b 1
)
.venv\Scripts\python.exe main.py
if errorlevel 1 pause
