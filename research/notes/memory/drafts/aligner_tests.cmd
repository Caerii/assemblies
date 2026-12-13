@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
set ASSEMBLIES_REQUIRE_DEVICE=fused
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider neural_assemblies/tests/test_scheduled_aligner.py neural_assemblies/tests/test_hashed_aligner_parity.py neural_assemblies/tests/test_organ_semantics.py neural_assemblies/tests/test_word_capacity_runner.py neural_assemblies/tests/test_word_capacity_ladder_runner.py neural_assemblies/tests/test_maintained_gate_contract.py neural_assemblies/tests/test_memory_throughput.py
