@echo off
setlocal
set "TOOLS=%~dp0"
set "RELEASE="
set /p "RELEASE="<"%TOOLS%runtime-id.txt"
if not defined RELEASE goto failed
set "RUNTIME=%LOCALAPPDATA%\SABG\research\%RELEASE%"
set "PYTHON=%RUNTIME%\Scripts\python.exe"
if not exist "%PYTHON%" goto setup
if exist "%RUNTIME%\ready.txt" goto ready

:setup
set "WHEEL="
for %%W in ("%TOOLS%sabg_analysis-*.whl") do set "WHEEL=%%~fW"
if not exist "%WHEEL%" goto failed
echo Preparing the local SABG environment. Internet access is needed on first run.
"%TOOLS%uv.exe" venv --allow-existing --managed-python --python 3.12 "%RUNTIME%"
if errorlevel 1 goto failed
"%TOOLS%uv.exe" pip install --python "%PYTHON%" --requirements "%TOOLS%research-requirements.txt" "%WHEEL%[gui]"
if errorlevel 1 goto failed
"%TOOLS%uv.exe" pip check --python "%PYTHON%"
if errorlevel 1 goto failed
echo ready>"%RUNTIME%\ready.txt"
if errorlevel 1 goto failed

:ready
endlocal & set "SABG_PYTHON=%PYTHON%"
exit /b 0

:failed
echo SABG could not prepare the research environment. Keep the error above for support.
exit /b 1
