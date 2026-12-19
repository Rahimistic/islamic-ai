@echo off
setlocal
set PYTHONPATH=c:\AI
"c:\AI\.venv\Scripts\python.exe" -m islamic_ai.web.server %*
