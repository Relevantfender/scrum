@echo off
title SCRUM Validator - Running
echo ============================================
echo    SCRUM Validator - Starting Servers
echo ============================================
echo.

:: Get the directory where this script is located
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

:: Check if virtual environment exists
if not exist "env\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found.
    echo Please run install.bat first.
    pause
    exit /b 1
)

echo [1/4] Activating virtual environment...
call "env\Scripts\activate.bat"
echo      Done.
echo.

echo [2/4] Starting backend server (port 8000)...
start "SCRUM Backend" cmd /c "cd /d "%SCRIPT_DIR%backend" && "%SCRIPT_DIR%env\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000"
echo      Done.
echo.

echo [3/4] Starting frontend server (port 5500)...
start "SCRUM Frontend" cmd /c "cd /d "%SCRIPT_DIR%frontend" && "%SCRIPT_DIR%env\Scripts\python.exe" -m http.server 5500"
echo      Done.
echo.

:: Wait a moment for servers to start
echo [4/4] Waiting for servers to start...
timeout /t 3 /nobreak >nul
echo      Done.
echo.

echo ============================================
echo    Opening browser...
echo ============================================
start http://127.0.0.1:5500

echo.
echo Servers are running:
echo   - Backend:  http://127.0.0.1:8000
echo   - Frontend: http://127.0.0.1:5500
echo.
echo Close this window to stop the servers.
echo (Or close the individual server windows)
echo.
pause
