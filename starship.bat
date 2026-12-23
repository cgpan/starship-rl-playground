@echo off
rem Runs the playground with its own Python, so that you don't have to activate .venv first.
if not exist "%~dp0.venv\Scripts\starship.exe" (
    echo The playground is not installed in this folder yet. Type: install
    exit /b 1
)
rem There is no such label, so Windows is done with this file before the playground starts.
rem Otherwise Ctrl+C would make it ask "Terminate batch job (Y/N)?"
goto done 2>nul || "%~dp0.venv\Scripts\starship.exe" %*
