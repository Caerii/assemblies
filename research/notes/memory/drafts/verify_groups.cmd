@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
set ASSEMBLIES_REQUIRE_DEVICE=fused
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider neural_assemblies/tests/test_memory_throughput.py
.venv\Scripts\python.exe -m research.replay research/results/runs/memory.onset/onset-20261002-r3/results.json --cells 4000/10/0.5
