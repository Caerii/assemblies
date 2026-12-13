@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner sequences --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag sequences-smoke-20261006 --seeds 322 323 324 --cells 2000:60:0.5
