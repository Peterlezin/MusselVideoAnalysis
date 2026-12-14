@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv-ml\Scripts\python.exe"
if not exist "%PYTHON%" (
 echo ERROR: Python environment not found.
 pause
 exit /b 1
)
"%PYTHON%" -c "import openpyxl" >nul 2>&1
if errorlevel 1 (
 echo ERROR: openpyxl is not installed. Run:
 echo "%PYTHON%" -m pip install openpyxl
 pause
 exit /b 1
)
"%PYTHON%" "%~dp0mussel_inventory.py" "D:\Movement Analysis"
if errorlevel 1 echo ERROR: Inventory failed.
pause
