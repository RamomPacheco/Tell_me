Write-Host "==> Criando ambiente virtual (.venv)"
python -m venv .venv

Write-Host "==> Ativando ambiente virtual"
. .\.venv\Scripts\Activate.ps1

Write-Host "==> Atualizando pip"
python -m pip install --upgrade pip

Write-Host "==> Instalando dependencias do projeto"
pip install -r requirements.txt

Write-Host "==> Verificando Ollama"
try {
    ollama list | Out-Null
    Write-Host "Ollama encontrado."
} catch {
    Write-Host "Ollama nao encontrado no PATH. Instale em: https://ollama.com/download"
}

Write-Host "==> Baixando modelo padrao (phi4) se necessario"
ollama pull phi4

Write-Host "==> Setup concluido. Rode o app com:"
Write-Host ".\.venv\Scripts\Activate.ps1"
Write-Host "python app/main.py"
