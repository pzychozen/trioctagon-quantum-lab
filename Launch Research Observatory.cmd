@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set "LAB_PYTHON=%~dp0.venv\Scripts\python.exe"
if defined QKLAB_PYTHON set "LAB_PYTHON=%QKLAB_PYTHON%"
if not exist "%LAB_PYTHON%" (
    echo Create the isolated .venv first. See INSTALL.md.
    echo py -3.11 -m venv .venv
    echo .venv\Scripts\python.exe -m pip install -r requirements-native.txt
    pause
    exit /b 1
)
"%LAB_PYTHON%" -I -B research_observatory.py %*
if errorlevel 1 pause
