@echo off
setlocal
set "REPORT=%USERPROFILE%\SABG\Check-GPU.json"
echo Analyzing a demo image on CUDA. The first run may download the model.
start "" /wait "%~dp0SABG.exe" --verify cuda --report "%REPORT%"
set "RESULT=%ERRORLEVEL%"
if exist "%REPORT%" start "" notepad.exe "%REPORT%"
if not "%RESULT%"=="0" echo The CUDA check failed. See the report for the cause.
pause
exit /b %RESULT%
