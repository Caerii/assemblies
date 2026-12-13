@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner degree-law --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag degree-law-smoke-20261002 --seeds 202 203 204 --cells 2500:25:0.4,12000:60:0.5
