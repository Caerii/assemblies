@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe -m research.runner onset --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag onset-smoke-20261002 --seeds 162 163 164 --cells 4000:60:0.5,8000:100:0.05
.venv\Scripts\python.exe -m research.runner regimes --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag regimes-smoke-20261002 --seeds 182 183 184 --cells 4000:10:0.5,10000:100:0.01
