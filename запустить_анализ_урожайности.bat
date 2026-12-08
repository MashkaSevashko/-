@echo off
cd /d "%~dp0"
py -3 -m streamlit run urozhainost_dashboard.py --server.address=127.0.0.1 --server.port=8501
if errorlevel 1 pause
