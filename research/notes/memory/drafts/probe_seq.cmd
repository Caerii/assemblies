@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe research\notes\memory\drafts\probe_seq.py %1 %2
