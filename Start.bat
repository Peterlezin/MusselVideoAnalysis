@echo off
setlocal
cd /d "%~dp0" || goto fail
set "PYTHON=%~dp0.venv-ml\Scripts\python.exe"
set "APP=%~dp0mussel_main_v7_1.py"
if not exist "%PYTHON%" (
    echo ERROR: Python environment not found: "%PYTHON%"
    goto fail
)
if not exist "%APP%" (
    echo ERROR: Application not found: "%APP%"
    goto fail
)
"%PYTHON%" "%APP%"
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Application could not start or exited with an error.
pause
exit /b 1
