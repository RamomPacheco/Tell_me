#!/usr/bin/env bash
set -euo pipefail

echo "==> Criando ambiente virtual (.venv)"
python3 -m venv .venv

echo "==> Ativando ambiente virtual"
source .venv/bin/activate

echo "==> Atualizando pip"
python -m pip install --upgrade pip

echo "==> Instalando dependencias do projeto"
pip install -r requirements.txt

echo "==> Verificando Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama nao encontrado no PATH. Instale em: https://ollama.com/download"
else
  echo "Ollama encontrado."
fi

echo "==> Baixando modelo padrao (phi4) se necessario"
ollama pull phi4 || true

echo "==> Setup concluido."
echo "Para iniciar:"
echo "1) source .venv/bin/activate"
echo "2) ollama serve   (em outro terminal)"
echo "3) python app/main.py"
