@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "project_python=.venv\Scripts\python.exe"

if not exist "%project_python%" (
    echo Creating the project environment with Python 3.12...
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)

"%project_python%" -c "from importlib.util import find_spec; import sys; sys.exit(not all(find_spec(m) for m in ('numpy', 'PIL', 'PyQt5', 'numba')))"
if errorlevel 1 (
    echo Installing project dependencies...
    "%project_python%" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)

start "" ".venv\Scripts\pythonw.exe" app.py
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Setup failed. Check the message above. A new installation requires Python 3.12 and the Windows py launcher.
popd
pause
exit /b 1
