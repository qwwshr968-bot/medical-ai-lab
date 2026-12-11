@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo Project Python .venv is missing. Run scripts\setup_environment.ps1 first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" scripts\serve.py
if errorlevel 1 (
    echo Medical AI Lab could not start. Review outputs\logs\streamlit.log.
    pause
    exit /b 1
)
