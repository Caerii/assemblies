@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.replay research/results/runs/memory.onset/onset-20261002-r3/results.json --cells 2000/60/0.5
