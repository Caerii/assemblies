@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
set ASSEMBLIES_REQUIRE_DEVICE=fused
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider neural_assemblies/tests/test_memory_throughput.py
.venv\Scripts\python.exe -m research.replay research/results/runs/memory.threshold-law/threshold-law-20261001/results.json --cells 8000/100/0.05 4000/60/0.5
