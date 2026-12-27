@echo off
setlocal
call "%~1\tools\Setup-Python.cmd"
if errorlevel 1 exit /b 1
"%SABG_PYTHON%" "%~dp0check_notebooks.py" "%~1\notebooks"
exit /b %ERRORLEVEL%
