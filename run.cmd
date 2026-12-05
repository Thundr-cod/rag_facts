@echo off
:: facts. for Windows: type the path to this file in a terminal, e.g. E:\facts\run
:: (WindowsLaunch.bat runs this for double-click). All logic lives in .system\facts-windows.exe.
title facts.
chcp 65001 <nul >nul

:: Kill an engine left running by a crashed session (it would hold RAM and VRAM). Only this
:: drive's engine: a llama-server the user runs for something else is left alone.
powershell -NoProfile -Command "$s = [IO.Path]::GetFullPath('%~dp0.system\'); Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($s, 'OrdinalIgnoreCase') } | Stop-Process -Force" <nul >nul 2>&1

:: Remove the "downloaded from the internet" mark so SmartScreen doesn't block the unsigned files.
powershell -NoProfile -Command "Get-ChildItem -LiteralPath '%~dp0.system' -Recurse -File | Unblock-File" <nul >nul 2>&1

if not exist "%~dp0.system\facts-windows.exe" (
    echo.
    echo   [ERROR] .system\facts-windows.exe is missing.
    echo   Your antivirus may have removed it. Check Windows Security - Protection History,
    echo   restore the file and add an exclusion.
    echo   Need help? Visit opensourceeverything.io and use the support chat.
    echo   This build is a fork, kept at github.com/Thundr-cod/rag_facts.
    echo.
    exit /b 1
)

cls
"%~dp0.system\facts-windows.exe" %*
