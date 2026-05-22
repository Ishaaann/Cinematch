@echo off
title CineMatch - Movie Recommender
echo.
echo  ========================================
echo    CineMatch - Starting up...
echo  ========================================
echo.

cd /d "%~dp0"

:: Kill any existing servers on these ports
echo  [1/3] Cleaning up old processes...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING 2^>nul') do taskkill /F /PID %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5173 ^| findstr LISTENING 2^>nul') do taskkill /F /PID %%a >nul 2>&1

:: Start FastAPI backend in background
echo  [2/3] Starting backend (model training ~1-2 min)...
start "" /B cmd /C "cd /d "%~dp0" && python -m uvicorn api:app --host 0.0.0.0 --port 8000"

:: Start React frontend in background
echo  [3/3] Starting frontend...
start "" /B cmd /C "cd /d "%~dp0frontend" && npm run dev -- --port 5173"

:: Wait for backend to be ready
echo         Waiting for model to load...
:wait_loop
timeout /t 3 /nobreak >nul 2>&1
python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')" >nul 2>&1
if errorlevel 1 goto wait_loop

:: Open browser
echo.
echo  ========================================
echo    Ready! Opening browser...
echo  ========================================
echo.
start "" http://localhost:5173

echo  Backend:  http://localhost:8000
echo  Frontend: http://localhost:5173
echo.
echo  Press any key to stop servers and exit.
pause >nul
