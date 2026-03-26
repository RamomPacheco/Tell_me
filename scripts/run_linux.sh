#!/usr/bin/env bash
set -euo pipefail

if [ ! -f ".venv/bin/activate" ]; then
  echo "Ambiente virtual nao encontrado."
  echo "Rode primeiro: ./scripts/setup_linux.sh"
  exit 1
fi

source .venv/bin/activate

echo "Iniciando app em http://127.0.0.1:7860"
python app/main.py
