@echo off
setlocal
cd /d "%~dp0"
python launch_local.py --check
if errorlevel 1 (
  echo Fix the missing requirements or files before launching.
  pause
  exit /b 1
)
python launch_local.py %*
endlocal
