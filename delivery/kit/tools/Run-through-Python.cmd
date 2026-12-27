@echo off
setlocal
call "%~dp0Setup-Python.cmd"
if errorlevel 1 goto failed
"%SABG_PYTHON%" "%~dp0launcher.py"
if errorlevel 1 goto failed
exit /b 0
:failed
pause
exit /b 1
