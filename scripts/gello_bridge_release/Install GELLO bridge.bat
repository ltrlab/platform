@echo off
setlocal EnableExtensions
title GELLO bridge installer
echo ============================================================
echo   GELLO bridge for Helm on Minerva - installer
echo ============================================================
echo.

rem Python 3.12 exactly: the bridge's dependencies are locked to it. The Microsoft Store's Python does not do: Windows
rem keeps what it writes under AppData to itself, so the bridge would not find its own environment.
set "PY="
if exist "%LOCALAPPDATA%\Minerva\Python312\python.exe" set "PY=%LOCALAPPDATA%\Minerva\Python312\python.exe"
if not defined PY for /f "delims=" %%P in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%P"
if defined PY echo "%PY%" | find /i "WindowsApps" >nul && set "PY="
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY if exist "%ProgramFiles%\Python312\python.exe" set "PY=%ProgramFiles%\Python312\python.exe"
if not defined PY goto nopython

set "PACKAGE="
for %%F in ("%~dp0gello-bridge-??????????.zip") do set "PACKAGE=%%~fF"
if not defined PACKAGE goto nopackage

echo Python:  "%PY%"
echo Package: "%PACKAGE%"
echo.
echo Windows will ask for permission once: the bridge starts with the computer.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_gello_bridge.ps1" -Package "%PACKAGE%" -Python "%PY%"
set "CODE=%ERRORLEVEL%"
echo.
if not "%CODE%"=="0" (
    echo The GELLO bridge was not installed. What went wrong is above.
    goto end
)
echo Installed. It cannot reach Minerva yet: this computer's key has to be authorized there, once.
echo README.txt, step 3, says how. The key to authorize:
echo.
type "%LOCALAPPDATA%\Minerva\keys\gello_bridge_ed25519.pub"
goto end

:nopython
set "CODE=1"
echo Python 3.12 is needed, from python.org and not from the Microsoft Store. Install it with this, then run this again:
echo.
echo     winget install -e --id Python.Python.3.12
goto end

:nopackage
set "CODE=1"
echo The package gello-bridge-....zip is not beside this file. Extract the whole download first, then run it from there.

:end
echo.
if not defined GELLO_NO_PAUSE pause
exit /b %CODE%
