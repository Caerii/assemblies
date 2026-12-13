@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner sequence_length --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag sequence-length-smoke-20261006 --seeds 342 343 344 --cells 2000:60:0.5
