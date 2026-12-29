@echo off
rem Sets up the GPU version of PyTorch in its own .venv folder and runs the project.
rem If it stops, start it again: finished parts are skipped.
cd /d "%~dp0"

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo.
    echo NO NVIDIA GPU FOUND ON THIS PC.
    echo The full run would take days here. Use run_on_colab.ipynb instead,
    echo or run this file on the PC that has the NVIDIA card.
    echo If this PC does have an NVIDIA card, install its driver first:
    echo https://www.nvidia.com/drivers
    pause
    exit /b 1
)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if not exist .venv\ready.txt (
    echo Setting up. This downloads about 2.5 GB, only the first time.
    if not exist .venv\Scripts\python.exe python -m venv .venv || goto failed
    .venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 || goto failed
    .venv\Scripts\python -m pip install -r requirements.txt || goto failed
    echo ok> .venv\ready.txt
)

.venv\Scripts\python test_code.py || goto failed
.venv\Scripts\python check_pc.py || goto failed
.venv\Scripts\python main.py %* || goto failed
echo.
echo FINISHED. The tables and figures are in the results folder.
pause
exit /b 0

:failed
echo.
echo STOPPED. Copy the message above. You can start this file again to continue.
pause
exit /b 1
