@echo off
rem Installs the playground on Windows, into this folder and nowhere else.
rem Type "install" in Command Prompt, or double-click this file.
setlocal
cd /d "%~dp0"
echo %cmdcmdline% | find /i "%~nx0" >nul && set "CLICKED=yes"

rem "py" comes with Python from python.org, and "python" with Anaconda.
set "PYTHON="
for %%P in ("py -3" "python") do if not defined PYTHON (
    %%~P -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "PYTHON=%%~P"
)
if not defined PYTHON (
    echo The playground needs Python 3.11 or newer.
    echo Get it from https://www.python.org/downloads/ and then run this again.
    goto failed
)

if not exist ".venv\Scripts\python.exe" (
    echo Giving the playground a Python of its own, in .venv ...
    %PYTHON% -m venv .venv || goto failed
)
set "PYTHON=.venv\Scripts\python.exe"

set "KIND=cpu"
where nvidia-smi >nul 2>nul && set "KIND=cu132"
if %KIND%==cpu (
    echo Found no NVIDIA card. Installing PyTorch for the CPU ...
) else (
    echo Installing PyTorch for your NVIDIA card. This downloads a few GB ...
    rem pip would be content with a PyTorch for CPUs if there is one already.
    %PYTHON% -c "import sys, torch; sys.exit(torch.version.cuda is None)" >nul 2>nul || %PYTHON% -m pip uninstall -y torch >nul 2>nul
)
%PYTHON% -m pip install torch --index-url https://download.pytorch.org/whl/%KIND% || goto failed
echo Installing the playground ...
%PYTHON% -m pip install -e . || goto failed

echo.
.venv\Scripts\starship.exe benchmark --envs 256 || goto failed
echo.
echo Ready. In this folder, you can now type:
echo   starship new my_agent.py      to write a starter agent that you can change
echo   starship train my_agent.py    to train it and watch it learn in your browser
if defined CLICKED pause
exit /b 0

:failed
echo.
echo That did not work. The lines above say why.
if defined CLICKED pause
exit /b 1
