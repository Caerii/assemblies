@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner hierarchy --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag hierarchy-smoke-20261007 --seeds 462 463 464 --cells 4000:2000
