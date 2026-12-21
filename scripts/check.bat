@echo off
cd /d "%~dp0.."
call .\.venv\Scripts\activate.bat
python -m poethepoet check
set CHECK_RESULT=%errorlevel%
call .\.venv\Scripts\deactivate.bat
pause
exit /B %CHECK_RESULT%
