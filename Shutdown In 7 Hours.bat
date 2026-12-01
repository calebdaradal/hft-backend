@echo off
title Shutdown in 7 hours
rem Clear any earlier pending shutdown, then queue a new one (7 h = 25200 s)
shutdown /a >nul 2>&1
shutdown /s /t 25200
echo.
echo PC will shut down 7 hours from now (queued at %time%).
echo To cancel: open a terminal and run   shutdown /a
pause
