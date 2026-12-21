@echo off
chcp 65001 >nul
setlocal

set "ROOT=%~dp0"
set "UI_LIB=%ROOT%..\galaxy_ui_lib"
if not exist "%UI_LIB%" set "UI_LIB=F:\量化思考学习和测试\galaxy_ui_lib"
set "PYTHONPATH=%UI_LIB%;%ROOT%;%PYTHONPATH%"

if "%ASHARE_PORT%"=="" set "ASHARE_PORT=8877"

if "%ASHARE_PYTHON%"=="" set "ASHARE_PYTHON=F:\投资分析\venv\Scripts\python.exe"
set "PY=%ASHARE_PYTHON%"
if not exist "%PY%" (
    echo [错误] 未找到 Python 环境: %PY%
    echo [提示] 可通过环境变量 ASHARE_PYTHON 指定 python.exe 路径。
    pause
    exit /b 1
)

cd /d "%ROOT%"

echo ==================================================
echo   Self-Evolving Trader · A股工作台
echo   访问地址: http://127.0.0.1:%ASHARE_PORT%/ashare
echo ==================================================

start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:%ASHARE_PORT%/ashare"
"%PY%" -m ashare.server
endlocal
