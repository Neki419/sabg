@echo off
setlocal
pushd "%~dp0"
call "tools\Setup-Python.cmd"
if errorlevel 1 goto failed
"%SABG_PYTHON%" -m jupyterlab --ip=127.0.0.1 --ServerApp.default_url=/lab/tree/notebooks
if errorlevel 1 goto failed
popd
exit /b 0
:failed
pause
popd
exit /b 1
