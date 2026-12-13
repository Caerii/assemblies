@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner write_rules --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag write-rules-smoke-20261003 --seeds 302 303 304 --cells 2000:60:0.5,4000:20:0.5
