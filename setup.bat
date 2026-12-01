@echo off
setlocal
cd /d "%~dp0"
title Placement Prep Assistant - setup

rem Find Python 3: prefer the py launcher (3.12 first), then "python" on PATH.
set "PY="
for %%V in (3.12 3.11 3.13 3.10 3) do (
  if not defined PY (
    py -%%V -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo Python 3.10 or newer was not found on this computer.
  echo Install Python 3.12 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer.
  echo Then close and reopen VS Code and run setup.bat again.
  echo.
  if /i not "%~1"=="--no-pause" pause
  exit /b 1
)

%PY% scripts\setup_env.py %*
set "RC=%ERRORLEVEL%"
echo.
if /i not "%~1"=="--no-pause" pause
exit /b %RC%
