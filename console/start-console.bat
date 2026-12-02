@echo off
REM ALL Rack Operator Console - local launcher (Windows).
REM Double-click this file. It starts the console server and keeps this
REM window open; close the window (or press Ctrl+C) to stop the console.
setlocal
cd /d "%~dp0"
if not exist data mkdir data
echo Starting ALL Rack Operator Console...
echo Open http://localhost:8130 in Chrome or Edge.
echo.
runtime\bun.exe server.js
echo.
echo The console stopped. Press any key to close this window.
pause >nul
