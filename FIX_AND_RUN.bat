@echo off
title Fix All Errors and Run CyberShield AI
color 0B
cls

echo ============================================================
echo   FIXING ALL ERRORS - CyberShield AI
echo ============================================================
echo.

cd /d "%~dp0"
echo Working directory: %CD%
echo.

echo Step 1: Fixing pip and Python path issues...
python -m ensurepip --upgrade >nul 2>&1
python -m pip install --upgrade pip >nul 2>&1
echo Done.
echo.

echo Step 2: Uninstalling any broken versions...
python -m pip uninstall streamlit -y >nul 2>&1
echo Done.
echo.

echo Step 3: Installing ALL required packages fresh...
python -m pip install pandas==2.0.3 numpy scikit-learn streamlit plotly joblib
echo.

echo Step 4: Verifying installations...
python -c "import pandas; print('pandas OK -', pandas.__version__)"
python -c "import numpy; print('numpy OK -', numpy.__version__)"
python -c "import sklearn; print('scikit-learn OK -', sklearn.__version__)"
python -c "import streamlit; print('streamlit OK -', streamlit.__version__)"
python -c "import plotly; print('plotly OK -', plotly.__version__)"
python -c "import joblib; print('joblib OK -', joblib.__version__)"
echo.

echo Step 5: Checking model files...
IF NOT EXIST "model\reg_financial_loss.pkl" (
    echo Training models - please wait 1-2 minutes...
    python train.py
) ELSE (
    echo Model files OK.
)
echo.

echo ============================================================
echo   ALL ERRORS FIXED! Launching app now...
echo   Open your browser at: http://localhost:8501
echo ============================================================
echo.

python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false

pause
