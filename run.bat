@echo off
cd /d "%~dp0"
if not exist .venv py -3.12 -m venv .venv || goto :fail
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt || goto :fail
python -m streamlit run app.py
:fail
pause
