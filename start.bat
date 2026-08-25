@echo off
title Invexa-AI - Startup
echo ===================================================
echo 🚀 Starting Invexa-AI Processing System v2.0
echo ===================================================
echo.

:: Ensure we are in the correct directory
cd /d "%~dp0"

:: Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo ❌ Virtual environment not found in ".venv".
    echo Please create it and install requirements first.
    pause
    exit /b 1
)

:: Start FastAPI Backend in a new terminal window
echo 🔧 Launching FastAPI Backend...
start "Invexa-AI Backend (FastAPI)" cmd /k "call .venv\Scripts\activate && python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload"

:: Wait for a few seconds to let the backend initialize
echo ⏳ Waiting 5 seconds for backend to start...
timeout /t 5 /nobreak > nul

:: Start Streamlit Frontend in another new terminal window
echo 🎨 Launching Streamlit Frontend...
start "Invexa-AI Frontend (Streamlit)" cmd /k "call .venv\Scripts\activate && streamlit run frontend\streamlit_app.py"

echo.
echo ✅ Setup complete! 
echo - The Backend is running on http://localhost:8000
echo - The Frontend is running on http://localhost:8501
echo.
echo You can close this particular window, but keep the other two terminal windows open to keep the servers running!
echo.
pause
