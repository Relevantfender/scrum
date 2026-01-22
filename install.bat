@echo off
title SCRUM Validator - Installation
echo ============================================
echo    SCRUM Validator - Installation
echo ============================================
echo.

:: Get the directory where this script is located
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

:: Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

echo [1/3] Creating virtual environment...
if exist "env" (
    echo      Virtual environment already exists, recreating...
    rmdir /s /q "env"
)
python -m venv env
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)
echo      Done.
echo.

echo [2/3] Activating virtual environment...
call "env\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)
echo      Done.
echo.

echo [3/3] Installing dependencies (this may take a while)...
pip install --upgrade pip
pip install -r "backend\requirements.txt"
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)
echo      Done.
echo.

echo ============================================
echo    Installation completed successfully!
echo ============================================
echo.
echo You can now run the application using run.bat
echo.
pause
