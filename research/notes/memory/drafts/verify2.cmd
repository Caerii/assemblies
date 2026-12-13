@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
set ASSEMBLIES_REQUIRE_DEVICE=fused
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider neural_assemblies/tests/test_memory_throughput.py neural_assemblies/tests/test_scheduled_aligner.py neural_assemblies/tests/test_hashed_aligner_parity.py neural_assemblies/tests/test_word_capacity_runner.py
.venv\Scripts\python.exe -m research.replay research/results/runs/memory.threshold-law/threshold-law-20261001/results.json --cells 4000/60/0.5 4000/160/0.5
.venv\Scripts\python.exe research\notes\memory\drafts\replay_a4.py
