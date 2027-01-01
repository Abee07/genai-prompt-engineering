@echo off
setlocal
cd /d "%~dp0"

title AI Study ^& Coding Assistant

echo ==================================================
echo   AI Study ^& Coding Assistant (Streamlit)
echo ==================================================
echo.

if not exist ".env" if not exist "api_key.env" (
    echo [Note] Neither .env nor api_key.env was found.
    echo        Copy .env.example to .env and add GEMINI_API_KEY
    echo        to enable Gemini chat, RAG embeddings, and agent tools.
    echo        ^(Offline Tools Workbench will still work.^)
    echo.
)

echo Close this window or press Ctrl+C to stop the app.
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py
) else (
    echo Virtual environment ^(.venv^) not found. Trying system Python...
    python -m streamlit run app.py
)

if errorlevel 1 (
    echo.
    echo Failed to start the app. Make sure dependencies are installed:
    echo   pip install -r requirements.txt
)

echo.
pause
