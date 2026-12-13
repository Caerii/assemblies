@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner word-capacity-regime --p 0.05 --smoke --tag wc-regime-smoke-20261002 --seeds 222 223 224
