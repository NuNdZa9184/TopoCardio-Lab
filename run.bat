@echo off
chcp 65001 >nul
cd /d "%~dp0"
where pythonw >nul 2>&1
if not errorlevel 1 (
    start "" pythonw "%~dp0TopoCardioLab.pyw"
    exit /b 0
)
where pyw >nul 2>&1
if not errorlevel 1 (
    start "" pyw "%~dp0TopoCardioLab.pyw"
    exit /b 0
)
start "" python "%~dp0main.py"
exit /b 0
