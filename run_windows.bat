@echo off
title TransitPulse AI - Operations Hub Launcher
color 0B

echo ==========================================================
echo        TRANSITPULSE AI - PRODUCTION SYSTEM LAUNCHER
echo ==========================================================
echo.

:: Check Python installation
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH. Please install Python 3.10+
    pause
    exit /b 1
)

echo [1/3] Verifying and initializing database schema...
python -m scripts.seed_db
if %errorlevel% neq 0 (
    echo [WARNING] Database seed encountered a notice, proceeding with startup...
)

echo.
echo [2/3] Choose Execution Mode:
echo   [1] Full Stack Mode (FastAPI REST Backend + Streamlit Dashboard)
echo   [2] Streamlit Operations Dashboard Only (Integrated ML Engine)
echo   [3] Run Automated Test Suite (Pytest)
echo.
set /p mode="Enter choice [1, 2, or 3] (Default=2): "
if "%mode%"=="" set mode=2

if "%mode%"=="1" (
    echo.
    echo Starting FastAPI backend in a separate terminal window on http://localhost:8000...
    start "TransitPulse API" cmd /k "python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"
    timeout /t 3 /nobreak >nul
    echo Starting Streamlit Dashboard on http://localhost:8501...
    python -m streamlit run app.py
)

if "%mode%"=="2" (
    echo.
    echo Starting Streamlit Dashboard with Direct Engine on http://localhost:8501...
    python -m streamlit run app.py
)

if "%mode%"=="3" (
    echo.
    echo Running automated test suite...
    python -m pytest tests/ -v
    pause
)
