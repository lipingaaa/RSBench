@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
python -c "import numpy,scipy,sklearn" >nul 2>&1
if errorlevel 1 (
 echo Python environment missing dependencies. See manual.
 pause
 exit /b 1
)
set "out=example_%RANDOM%_%RANDOM%"
python score.py examples/location "%out%" --base examples/constant --track application
if errorlevel 1 (
 pause
 exit /b 1
)
start "" "%out%\index.html"
