@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner recovery --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag recovery-smoke-20261007 --seeds 362 363 364 --cells 2000:60:0.5
