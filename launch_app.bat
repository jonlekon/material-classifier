@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Could not find .venv\Scripts\python.exe.
    echo Put this launcher in the project folder beside .venv and src.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run "src\app.py" --server.address 127.0.0.1
if errorlevel 1 pause
