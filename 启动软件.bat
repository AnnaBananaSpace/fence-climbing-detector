@echo off
setlocal
cd /d "%~dp0"
if exist "bin\ClimbTrainer.exe" (
    start "" "%~dp0bin\ClimbTrainer.exe"
    exit /b 0
)
if exist "cpp_qt_app\build\ClimbTrainer.exe" (
    start "" "%~dp0cpp_qt_app\build\ClimbTrainer.exe"
    exit /b 0
)
echo Run build.ps1 to build ClimbTrainer first.
pause
exit /b 1
