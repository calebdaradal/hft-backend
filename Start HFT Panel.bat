@echo off
cd /d "%~dp0"
title HFT Control Panel
echo Starting HFT control panel at http://127.0.0.1:8765 ... (close this window to stop the panel; recorder/paper keep running)
".venv\Scripts\python.exe" -m hft ui
pause
