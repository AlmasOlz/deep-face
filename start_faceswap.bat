@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo ERROR: venv\Scripts\python.exe is missing. See README_RU.md.
  pause
  exit /b 1
)
"%~dp0venv\Scripts\python.exe" -u "%~dp0tools\launch_faceswap.py" %*
set "DLC_EXIT=%ERRORLEVEL%"
if not "%DLC_EXIT%"=="0" (
  echo.
  echo Deep-Live-Cam exited with error %DLC_EXIT%. See logs\faceswap-latest.log.
  pause
)
exit /b %DLC_EXIT%
