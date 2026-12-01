@echo off
setlocal
cd /d "%~dp0"
title Placement Prep Assistant

if not exist ".venv\Scripts\python.exe" (
  echo The project is not set up yet. Run setup.bat first.
  echo.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import streamlit, pymupdf, google.genai, pydantic" >nul 2>&1
if errorlevel 1 (
  echo Some packages are missing from .venv. Run setup.bat first.
  echo.
  pause
  exit /b 1
)

echo Starting the Placement Prep Assistant...
echo Your browser opens at http://localhost:8501 - if it does not, open that address yourself.
echo Keep this window open while you use the app. Press Ctrl+C here to stop it.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py %*
if errorlevel 1 (
  echo.
  echo The app stopped with an error - read the message above.
  pause
)
