@echo off
setlocal

echo ==> Criando ambiente virtual (.venv)
python -m venv .venv
if errorlevel 1 goto :error

echo ==> Ativando ambiente virtual
call .venv\Scripts\activate.bat
if errorlevel 1 goto :error

echo ==> Atualizando pip
python -m pip install --upgrade pip
if errorlevel 1 goto :error

echo ==> Instalando dependencias do projeto
pip install -r requirements.txt
if errorlevel 1 goto :error

echo ==> Verificando Ollama
where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama nao encontrado no PATH. Instale em: https://ollama.com/download
) else (
  echo Ollama encontrado.
)

echo ==> Baixando modelo padrao (phi4) se necessario
ollama pull phi4

echo ==> Setup concluido.
echo Para iniciar:
echo 1) call .venv\Scripts\activate.bat
echo 2) ollama serve   (em outro terminal)
echo 3) python app/main.py
goto :eof

:error
echo Falha durante o setup. Verifique as mensagens acima.
exit /b 1
