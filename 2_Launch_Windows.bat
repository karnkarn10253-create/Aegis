@echo off
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
    echo [INFO] Not installed yet. Please double-click 1_Install_Windows.bat first!
    pause
    exit /b 1
)
set "MPLCONFIGDIR=%~dp0.cache_mpl"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "PYTHONPATH=%~dp0"
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0desktop_app.py"
