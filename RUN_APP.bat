@echo off
title CyberShield AI
color 0A
cls
cd /d "%~dp0"
echo ============================================================
echo   CyberShield AI - Auto Setup and Launch
echo ============================================================
echo.
echo [1/3] Checking Python...
python --version 2^>nul
IF %ERRORLEVEL% NEQ 0 (
    color 0C
    echo ERROR: Python is NOT installed!
    echo Please download Python from https://www.python.org/downloads/
    echo IMPORTANT: Check the box "Add Python to PATH" during install.
    pause
    exit /b 1
)
echo Python found OK.
echo.
echo [2/3] Installing all required libraries...
python -m pip install --upgrade pip --quiet
python -m pip install pandas numpy scikit-learn streamlit plotly joblib
IF %ERRORLEVEL% NEQ 0 (
    color 0C
    echo ERROR: Installation failed. Check your internet connection.
    pause
    exit /b 1
)
echo.
echo All libraries installed successfully!
echo.
echo [3/3] Launching CyberShield AI...
echo    On FIRST RUN, the app will train ML models - takes ~60 seconds.
echo    Your browser will open automatically at: http://localhost:8501
echo    Press CTRL+C to stop the server.
echo ============================================================
echo.
python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
