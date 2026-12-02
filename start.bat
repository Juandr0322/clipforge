@echo off
rem ClipForge web app for Windows: double-click to start, close this window
rem to stop. The first run sets up .venv and installs requirements.
setlocal
cd /d "%~dp0"
title ClipForge

if not exist ".venv\Scripts\python.exe" (
    echo First run: setting up ClipForge. This takes a few minutes.
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo Could not create .venv. Install Python 3.11 or newer from python.org, then run this again.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Installing requirements failed. See the messages above.
        pause
        exit /b 1
    )
)

rem Best highlight model unless .env or the environment already set one.
if not defined CLIPFORGE_HL (
    findstr /b /c:"CLIPFORGE_HL=" .env >nul 2>&1 || set "CLIPFORGE_HL=anthropic:claude-sonnet-5-5"
)

rem Port: first argument, else CLIPFORGE_PORT (environment, then .env), else 8100.
rem A busy port is an error; ClipForge never picks another one.
set "PORT=8100"
if defined CLIPFORGE_PORT (
    set "PORT=%CLIPFORGE_PORT%"
) else (
    for /f "tokens=1,* delims==" %%a in ('findstr /b /c:"CLIPFORGE_PORT=" .env 2^>nul') do set "PORT=%%b"
)
if not "%~1"=="" set "PORT=%~1"

rem Open the browser once the server answers (up to 60 s), in the background.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command ^
  "for($i=0;$i -lt 120;$i++){try{$c=New-Object Net.Sockets.TcpClient('127.0.0.1',%PORT%);$c.Close();Start-Process 'http://localhost:%PORT%';break}catch{Start-Sleep -Milliseconds 500}}"

echo Starting ClipForge on http://localhost:%PORT%  (close this window to stop)
".venv\Scripts\python.exe" -m clipforge.cli serve --port %PORT%
echo.
echo ClipForge stopped.
pause
