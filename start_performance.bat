@echo off
setlocal
cd /d "%~dp0"
echo 1  Quality   128x128  (original)
echo 2  Balanced   96x96
echo 3  Turbo      64x64  (less detail)
choice /c 123 /n /m "Select mode [1/2/3]: "
if errorlevel 4 exit /b 1
if errorlevel 3 (set "DLC_SWAP_SIZE=64") else if errorlevel 2 (set "DLC_SWAP_SIZE=96") else (set "DLC_SWAP_SIZE=128")
call "%~dp0start_faceswap.bat"
