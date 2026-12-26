@echo off
cd /d "%~dp0backend"
if not exist .venv (
  echo Run the setup steps in README.md first.
  pause
  exit /b 1
)
call .venv\Scripts\activate
python -m uvicorn app.main:app --port 8000
