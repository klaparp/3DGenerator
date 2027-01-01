@echo off
setlocal
title 3D Generator
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0uv.exe" goto notunpacked
if not exist "%~dp0app\portable\start.py" goto notunpacked

rem Everything stays in this folder: no registry, no PATH, no files in your user profile.
set "UV_CACHE_DIR=%~dp0runtime\cache"
set "UV_PYTHON_INSTALL_DIR=%~dp0runtime\python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_NO_CONFIG=1"
set "TEMP=%~dp0runtime\temp"
set "TMP=%~dp0runtime\temp"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
if not exist "%~dp0runtime\temp" mkdir "%~dp0runtime\temp"
if not exist "%~dp0runtime\temp" goto readonly

rem One block, read as a whole before it runs: an update may replace this file. Exit code 75 = updated, start again.
(
"%~dp0uv.exe" run --no-project --python 3.13 "%~dp0app\portable\start.py"
if errorlevel 75 if not errorlevel 76 (
start "3D Generator" cmd /c Start.bat
exit /b 0
)
echo.
pause
exit /b
)

:notunpacked
echo Packa upp hela zip-filen till en egen mapp och starta Start.bat dar.
echo Unpack the whole zip file to a folder of its own and run Start.bat there.
pause
exit /b 1

:readonly
echo Det gar inte att skriva i mappen. Flytta den, till exempel till C:\3D.
echo This folder is read-only. Move it, for example to C:\3D.
pause
exit /b 1
