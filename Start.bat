@echo off
setlocal
cd /d "%~dp0"

set VENV_DIR=.venv
set PYEXE=%VENV_DIR%\Scripts\python.exe
set SETUP_MARKER=%VENV_DIR%\.setup_complete

if exist "%SETUP_MARKER%" goto :launch

REM python.exe existing but no marker means a previous setup attempt was
REM interrupted partway (e.g. network dropped mid pip-install) - without this
REM marker check, that half-installed venv would look "done" and the app
REM would fail with a raw Python import error instead of a clear setup
REM message. Falling through re-runs setup, which is safe either way (pip
REM skips anything already installed).

echo ============================================================
echo   Urdu Bayan Transcriber - first-time setup
echo   This only happens once and can take a few minutes.
echo   Please keep this window open.
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found on this computer.
    echo Please install Python 3.11 from https://www.python.org/downloads/
    echo ^(tick "Add python.exe to PATH" during install^), then run this file again.
    echo.
    pause
    exit /b 1
)

if not exist "%PYEXE%" (
    echo Creating the app environment...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo.
        echo Could not create the app environment. See the message above.
        pause
        exit /b 1
    )
)

echo Installing required components ^(this is the slow part^)...
"%PYEXE%" -m pip install --upgrade pip --quiet
"%PYEXE%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Installation failed. Check your internet connection and run this file again.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "tools\setup_ffmpeg.ps1"

echo complete > "%SETUP_MARKER%"
echo.
echo Setup complete.
echo.

:launch
"%PYEXE%" -m app.main
if errorlevel 1 (
    echo.
    echo The app closed with an error. See the message above.
    pause
)
