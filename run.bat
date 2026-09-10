@echo off
setlocal
cd /d "%~dp0"

set "ENV_NAME=ai-slide-presenter"
set "PORT=8808"

rem If conda is not in PATH and auto-detection fails, set this manually.
rem Example: set "CONDA_ACTIVATE=C:\Users\yourname\miniconda3\Scripts\activate.bat"
set "CONDA_ACTIVATE="

if defined CONDA_ACTIVATE (
    if exist "%CONDA_ACTIVATE%" (
        call "%CONDA_ACTIVATE%" "%ENV_NAME%"
        goto :after_activate
    )
    echo [ERROR] CONDA_ACTIVATE does not exist: "%CONDA_ACTIVATE%"
    goto :help
)

where conda >nul 2>nul
if not errorlevel 1 (
    call conda activate "%ENV_NAME%"
    goto :after_activate
)

for %%D in (
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\miniconda3"
    "%LOCALAPPDATA%\anaconda3"
    "%LOCALAPPDATA%\miniconda3"
    "%ProgramData%\anaconda3"
    "%ProgramData%\miniconda3"
    "C:\ProgramData\anaconda3"
    "C:\ProgramData\miniconda3"
) do (
    if exist "%%~D\Scripts\activate.bat" (
        call "%%~D\Scripts\activate.bat" "%ENV_NAME%"
        goto :after_activate
    )
)

echo [ERROR] Could not find conda activate.bat.
goto :help

:after_activate
if errorlevel 1 (
    echo [ERROR] Failed to activate conda environment "%ENV_NAME%".
    goto :help
)

start "" /b cmd /c "for /l %%i in (1,1,120) do @(curl.exe -s --max-time 1 http://127.0.0.1:%PORT% >nul 2>&1 && (start "" http://localhost:%PORT% & exit /b) || timeout /t 1 /nobreak >nul)"
python app.py --port %PORT%
set "APP_EXIT=%ERRORLEVEL%"

pause
exit /b %APP_EXIT%

:help
echo.
echo Edit run.bat and set CONDA_ACTIVATE to your activate.bat path, for example:
echo set "CONDA_ACTIVATE=C:\Users\%USERNAME%\miniconda3\Scripts\activate.bat"
echo.
echo Or run manually:
echo conda activate %ENV_NAME%
echo python app.py --port %PORT%
pause
exit /b 1
