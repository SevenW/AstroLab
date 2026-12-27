@echo off
rem Creates a virtual environment outside the (synced) project folder on first run.
rem Override the location with ASTROLAB_VENV.
setlocal
if "%ASTROLAB_VENV%"=="" set "ASTROLAB_VENV=%LOCALAPPDATA%\AstroLab\venv"
if not exist "%ASTROLAB_VENV%\Scripts\python.exe" (
  python -m venv "%ASTROLAB_VENV%" || exit /b 1
  "%ASTROLAB_VENV%\Scripts\python.exe" -m pip install --upgrade pip
)
fc /b "%~dp0requirements.txt" "%ASTROLAB_VENV%\requirements.installed" >nul 2>&1
if errorlevel 1 (
  "%ASTROLAB_VENV%\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt" || exit /b 1
  copy /y "%~dp0requirements.txt" "%ASTROLAB_VENV%\requirements.installed" >nul || exit /b 1
)
"%ASTROLAB_VENV%\Scripts\python.exe" -m astrolab %*
