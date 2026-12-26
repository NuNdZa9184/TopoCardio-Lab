@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo [1/3] Cleaning build, dist\TopoCardioLab, and previous release archive...
if exist "build" rmdir /s /q "build"
if exist "dist\TopoCardioLab" rmdir /s /q "dist\TopoCardioLab"
if exist "release\TopoCardioLab-win64.zip" del /q "release\TopoCardioLab-win64.zip"
if not exist "release" mkdir "release"

echo [2/3] Building TopoCardioLab.exe via PyInstaller...
python -m PyInstaller --noconfirm --clean TopoCardioLab.spec
if errorlevel 1 (
    echo ERROR: PyInstaller build failed!
    exit /b 1
)

echo [3/3] Packaging dist\TopoCardioLab into release\TopoCardioLab-win64.zip...
powershell -NoProfile -Command "Compress-Archive -Path 'dist\TopoCardioLab' -DestinationPath 'release\TopoCardioLab-win64.zip' -Force"
if errorlevel 1 (
    echo ERROR: Archive creation failed!
    exit /b 1
)

echo Done:
echo   EXE: dist\TopoCardioLab\TopoCardioLab.exe
echo   ZIP: release\TopoCardioLab-win64.zip
exit /b 0
