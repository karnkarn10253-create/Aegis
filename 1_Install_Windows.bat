@echo off
setlocal
cd /d "%~dp0"
set "SRC_DIR=%~dp0"
if "%SRC_DIR:~-1%"=="\" set "SRC_DIR=%SRC_DIR:~0,-1%"

echo ============================================================
echo   Aegis Photo Culler and Auto-Balance - Windows Installer
echo ============================================================
echo Current folder: %SRC_DIR%
echo.
echo Choose installation drive/folder:
echo   - Press ENTER to install in the current folder
echo   - Type B and press ENTER to open a Folder Picker window
echo   - Or type a full path (example: G:\Aegis or D:\Apps\Aegis)
echo.
set "TARGET_INPUT="
set /p "TARGET_INPUT=Install path [Enter=current, B=Browse]: "

set "APP_DIR=%SRC_DIR%"
if /i "%TARGET_INPUT%"=="B" (
    for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description = 'Select folder to install Aegis Photo Culler'; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath }"`) do set "PICKED_DIR=%%I"
    if defined PICKED_DIR set "APP_DIR=%PICKED_DIR%\Aegis Photo Culler"
) else if not "%TARGET_INPUT%"=="" (
    set "APP_DIR=%TARGET_INPUT:"=%"
)

if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
echo.
echo Target install folder: %APP_DIR%

if /i not "%APP_DIR%"=="%SRC_DIR%" (
    echo Copying program files to "%APP_DIR%"...
    if not exist "%APP_DIR%" mkdir "%APP_DIR%"
    xcopy /e /i /y /q "%SRC_DIR%\culler" "%APP_DIR%\culler" >nul
    xcopy /e /i /y /q "%SRC_DIR%\scripts" "%APP_DIR%\scripts" >nul
    xcopy /e /i /y /q "%SRC_DIR%\tests" "%APP_DIR%\tests" >nul
    for %%F in (desktop_app.py cli.py requirements.txt README.md 2_Launch_Windows.bat 3_Uninstall_Windows.bat) do (
        if exist "%SRC_DIR%\%%F" copy /y "%SRC_DIR%\%%F" "%APP_DIR%\%%F" >nul
    )
    cd /d "%APP_DIR%"
)

set "UV_PYTHON_INSTALL_DIR=%APP_DIR%\.python"
set "UV_CACHE_DIR=%APP_DIR%\.uv_cache"
set "HF_HOME=%APP_DIR%\models\hf_cache"
set "HUGGINGFACE_HUB_CACHE=%APP_DIR%\models\hf_cache"
set "MPLCONFIGDIR=%APP_DIR%\.cache_mpl"

set "UV_BIN="
where uv >nul 2>&1
if %errorlevel%==0 set "UV_BIN=uv"
if not defined UV_BIN if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_BIN (
    echo.
    echo [1/4] Installing uv...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"
)

echo.
echo [2/4] Setting up Python 3.12 virtual environment...
"%UV_BIN%" venv "%APP_DIR%\.venv" --python 3.12
if errorlevel 1 goto fail

echo.
echo [3/4] Checking GPU and installing PyTorch + AI libraries...
where nvidia-smi >nul 2>&1
if %errorlevel%==0 goto install_cuda
goto install_cpu

:install_cuda
echo [INFO] NVIDIA GPU detected - installing PyTorch CUDA 12.8...
"%UV_BIN%" pip install --python "%APP_DIR%\.venv\Scripts\python.exe" torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto fail
goto install_reqs

:install_cpu
echo [INFO] No NVIDIA GPU detected - installing PyTorch CPU version...
"%UV_BIN%" pip install --python "%APP_DIR%\.venv\Scripts\python.exe" torch torchvision
if errorlevel 1 goto fail

:install_reqs
"%UV_BIN%" pip install --python "%APP_DIR%\.venv\Scripts\python.exe" -r "%APP_DIR%\requirements.txt"
if errorlevel 1 goto fail

echo.
echo [4/4] Downloading AI models for offline use...
"%APP_DIR%\.venv\Scripts\python.exe" "%APP_DIR%\scripts\download_models.py"
if errorlevel 1 goto fail

echo.
echo ============================================================
echo   Installation Complete!
echo   Installed to: %APP_DIR%
echo   Double-click 2_Launch_Windows.bat inside that folder!
echo ============================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Installation failed. Please check internet connection and try again.
pause
exit /b 1
