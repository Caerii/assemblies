@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner tiling --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag tiling-smoke-20261006 --seeds 362 363 364 --cells 2000:60:0.5
