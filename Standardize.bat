@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv-ml\Scripts\python.exe"
if not exist "%PYTHON%" (
 echo ERROR: Python environment not found.
 pause
 exit /b 1
)
"%PYTHON%" -u "%~dp0mussel_standardize.py" "D:\Movement Analysis"
if errorlevel 1 echo ERROR: Standardization failed.
pause
