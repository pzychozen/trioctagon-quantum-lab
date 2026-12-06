@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set "SCALABLE_PYTHON=%~dp0.venv\Scripts\python.exe"
if defined QKLAB_PYTHON set "SCALABLE_PYTHON=%QKLAB_PYTHON%"
if not exist "%SCALABLE_PYTHON%" (
  echo Create an isolated .venv as described in INSTALL.md.
  echo For GPU use a separate environment and set QKLAB_PYTHON to its python.exe.
  pause
  exit /b 1
)
"%SCALABLE_PYTHON%" -I -B quantum_lab.py %*
if errorlevel 1 pause
