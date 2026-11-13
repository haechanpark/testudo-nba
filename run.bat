@echo off
REM Double-click to start the app. First run sets everything up (takes a minute or two).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Setting up for the first time...
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
    echo Could not create the environment. Is Python 3.11+ installed and on PATH?
    pause
    exit /b 1
)
if not exist .venv\installed.ok (
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install -r requirements.txt && echo ok> .venv\installed.ok
)
.venv\Scripts\python -m streamlit run app.py
pause
