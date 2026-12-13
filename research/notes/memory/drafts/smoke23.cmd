@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner recognition --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag recognition-smoke-a23-20261003 --seeds 262 263 264 --cells 4000:10:0.5,4000:160:0.5
