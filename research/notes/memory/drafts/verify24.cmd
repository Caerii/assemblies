@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
set ASSEMBLIES_REQUIRE_DEVICE=fused
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider neural_assemblies/tests/test_memory_throughput.py
.venv\Scripts\python.exe -m research.replay research/results/runs/memory.onset/onset-20261002-r3/results.json --cells 2000/60/0.5
.venv\Scripts\python.exe -m research.runner criticality --registration research/notes/memory/PREREG_refraction_memory.md --smoke --tag criticality-smoke-20261003 --seeds 282 283 284 --cells 2000:60:0.5,16000:60:0.5
