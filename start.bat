@echo off
setlocal EnableExtensions
title Invexa-AI - Startup
echo ===================================================
echo Starting Invexa-AI Fraud ^& SOC Platform v2.0
echo ===================================================
echo.

:: Always run from the repository root
cd /d "%~dp0"

:: Verify virtual environment
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found in ".venv".
    echo Create it with: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

:: Safe localhost defaults (override via environment variables when needed)
if "%API_HOST%"=="" set "API_HOST=127.0.0.1"
if "%API_PORT%"=="" set "API_PORT=8000"
if "%STREAMLIT_PORT%"=="" set "STREAMLIT_PORT=8501"
if "%API_BASE%"=="" set "API_BASE=http://127.0.0.1:%API_PORT%"
if "%AUTH_ENABLED%"=="" set "AUTH_ENABLED=false"

echo Config: API=%API_HOST%:%API_PORT% ^| Streamlit=%STREAMLIT_PORT% ^| AUTH_ENABLED=%AUTH_ENABLED%
if /I "%AUTH_ENABLED%"=="false" (
    echo [INFO] AUTH_ENABLED=false ^(local dev mode^). Set AUTH_ENABLED=true and INVEXA_SECRET_KEY for secured access.
)
echo.

:: Launch FastAPI Backend (localhost-bound by default)
echo [1/3] Launching FastAPI Backend...
start "Invexa-AI Backend (FastAPI)" cmd /k "call .venv\Scripts\activate && set AUTH_ENABLED=%AUTH_ENABLED%&& python -m uvicorn backend.api.main:app --host %API_HOST% --port %API_PORT% --reload"

:: Wait until /api/health responds (max ~20 seconds)
echo [2/3] Waiting for backend health check...
set /a TRIES=0
:wait_loop
set /a TRIES+=1
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri '%API_BASE%/api/health' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
if %ERRORLEVEL%==0 goto backend_ready
if %TRIES% GEQ 10 (
    echo [WARN] Backend did not respond yet at %API_BASE%/api/health. Launching UI anyway.
    goto launch_ui
)
timeout /t 2 /nobreak > nul
goto wait_loop

:backend_ready
echo [OK] Backend is healthy at %API_BASE%/api/health

:launch_ui
:: Launch Streamlit Frontend (includes Security Ops SOC tab)
echo [3/3] Launching Streamlit Dashboard...
start "Invexa-AI Frontend (Streamlit)" cmd /k "call .venv\Scripts\activate && set API_BASE=%API_BASE%&& streamlit run frontend\streamlit_app.py --server.address 127.0.0.1 --server.port %STREAMLIT_PORT% --browser.gatherUsageStats false"

echo.
echo ===================================================
echo Setup complete!
echo   - Dashboard:    http://127.0.0.1:%STREAMLIT_PORT%  ^(open "Security Ops" tab for SOC^)
echo   - API Base:     %API_BASE%
echo   - API Docs:     %API_BASE%/docs
echo   - Health Check: %API_BASE%/api/health
echo ===================================================
echo.
echo Keep the Backend and Frontend terminal windows open while using Invexa-AI.
echo.
pause
