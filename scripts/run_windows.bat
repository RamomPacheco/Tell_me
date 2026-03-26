@echo off
setlocal

if not exist ".venv\Scripts\activate.bat" (
  echo Ambiente virtual nao encontrado.
  echo Rode primeiro: .\scripts\setup_windows.bat
  exit /b 1
)

call .venv\Scripts\activate.bat
if errorlevel 1 (
  echo Falha ao ativar ambiente virtual.
  exit /b 1
)

echo Iniciando app em http://127.0.0.1:7860
python app/main.py
