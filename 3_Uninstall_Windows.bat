@echo off
setlocal
cd /d "%~dp0"
set "APP_DIR=%~dp0"

echo ============================================================
echo   Aegis Photo Culler - Windows Uninstaller
echo ============================================================
echo Folder: %APP_DIR%
echo.
echo Choose an option (your RAW photos are NEVER touched):
echo   1) Clear Preview Cache only (keep app installed)
echo   2) Full Uninstall (remove Python, libraries, AI models, cache, backups)
echo   3) Cancel
echo.
set /p CHOICE=Enter 1, 2, or 3 and press Enter: 

if "%CHOICE%"=="1" goto clear_cache
if "%CHOICE%"=="2" goto full_uninstall
echo Cancelled.
pause
exit /b 0

:clear_cache
if exist "%APP_DIR%cache" rmdir /s /q "%APP_DIR%cache"
if exist "%APP_DIR%.cache_mpl" rmdir /s /q "%APP_DIR%.cache_mpl"
echo.
echo [OK] Preview cache cleared!
pause
exit /b 0

:full_uninstall
set /p CONFIRM=Confirm full uninstall? Type YES and press Enter: 
if /i not "%CONFIRM%"=="YES" (
    echo Cancelled.
    pause
    exit /b 0
)
for %%D in (.venv .python .uv_cache models cache backups .cache_mpl) do (
    if exist "%APP_DIR%%%D" rmdir /s /q "%APP_DIR%%%D"
)
echo.
echo [OK] Full uninstall complete! You can now delete this folder safely.
pause
exit /b 0
