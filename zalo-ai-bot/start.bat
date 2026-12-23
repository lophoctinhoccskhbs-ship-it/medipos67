@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong Zalo AI Bot...
python bot.py
if errorlevel 1 (
    echo.
    echo Bot da dung voi ma loi %errorlevel%.
    pause
)
