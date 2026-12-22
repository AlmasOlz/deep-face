@echo off
setlocal
set "OBS_DIR=C:\Program Files\obs-studio\bin\64bit"
if not exist "%OBS_DIR%\obs64.exe" (
  echo ERROR: OBS Studio was not found. See README_RU.md.
  pause
  exit /b 1
)
start "" /D "%OBS_DIR%" "%OBS_DIR%\obs64.exe" --profile "Deep-Live-Cam" --collection "Deep-Live-Cam" --startvirtualcam
if errorlevel 1 pause
