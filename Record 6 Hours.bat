@echo off
cd /d "%~dp0"
title HFT Recorder - 6 hour run (keep this window open)
echo Starting recorder...
".venv\Scripts\python.exe" -m hft recorder start
echo.
echo Started at %date% %time%. Recording for exactly 6 hours (21600 s).
echo DO NOT close this window - it performs the stop. Stop early: close it, then Stop in the panel.
powershell -NoProfile -Command "Start-Sleep -Seconds 21600"
echo.
echo 6 hours done at %date% %time%. Stopping recorder (flushes data)...
".venv\Scripts\python.exe" -m hft recorder stop
echo.
".venv\Scripts\python.exe" -m hft recorder status
echo.
echo Recorder stopped. You can close this window.
pause
