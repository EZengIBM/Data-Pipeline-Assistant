@echo off
setlocal enabledelayedexpansion

:: Navigate to script directory
cd /d "%~dp0"

title Data Pipeline Assistant (Local On-Device)

echo ========================================================
echo        Data Pipeline Assistant - Local Engine
echo ========================================================
echo.

:: Detect Python executable
set "PYTHON_EXE="

:: 1. Check virtual environments first
if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
)

:: 2. Check local user Python installations
if not defined PYTHON_EXE (
    if exist "%LOCALAPPDATA%\Python\pythoncore-3.15-64\python.exe" (
        set "PYTHON_EXE=%LOCALAPPDATA%\Python\pythoncore-3.15-64\python.exe"
    ) else if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
        set "PYTHON_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
    )
)

:: 3. Check system PATH
if not defined PYTHON_EXE (
    for /f "tokens=*" %%i in ('where python 2^>nul') do (
        echo "%%i" | findstr /i "WindowsApps" >nul
        if errorlevel 1 (
            if not defined PYTHON_EXE set "PYTHON_EXE=%%i"
        )
    )
)

:: 4. Fallback to generic python command
if not defined PYTHON_EXE (
    set "PYTHON_EXE=python"
)

echo [INFO] Using Python: !PYTHON_EXE!

:: Auto-initialize Streamlit credentials and config
"!PYTHON_EXE!" "%~dp0setup_streamlit.py" >nul 2>nul

:: Verify dependencies
"!PYTHON_EXE!" -c "import streamlit, pandas, pydantic, duckdb, plotly" >nul 2>nul
if %errorlevel% neq 0 (
    echo [WARN] Installing required dependencies...
    "!PYTHON_EXE!" -m pip install -r "%~dp0requirements.txt"
    if %errorlevel% neq 0 (
        echo [ERROR] Could not install dependencies. Please check your Python installation.
        pause
        exit /b 1
    )
)

:: Free port 8501 if a lingering process from a previous run is holding it
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }" >nul 2>nul

echo.
echo ========================================================
echo   Web Server Running At: http://localhost:8501
echo   Leave this window open while using the app.
echo ========================================================
echo.

:: Open exactly 1 new tab in your existing Chrome/default browser window
start "" /b "!PYTHON_EXE!" -c "import time, webbrowser; time.sleep(1.5); webbrowser.open('http://localhost:8501')"

:: Start Streamlit server in headless mode so it doesn't open a duplicate tab
"!PYTHON_EXE!" -m streamlit run "%~dp0app_ui.py" --server.address=localhost --server.port=8501 --server.headless=true --browser.gatherUsageStats=false

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application stopped with error code %errorlevel%.
    pause
)
