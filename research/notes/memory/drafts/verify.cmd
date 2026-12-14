@echo off
cd /d C:\Github\assemblies
call scripts\cuda-dev.cmd >nul 2>nul
.venv\Scripts\python.exe research\notes\memory\drafts\replay_a4.py
.venv\Scripts\python.exe research\notes\memory\drafts\replay_a17.py
