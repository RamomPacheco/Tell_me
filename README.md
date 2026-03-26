# Tell_me

Aplicativo local para treino de conversacao, traducao e pronuncia em ingles com suporte a portugues brasileiro.

## Recursos

- Conversa por audio/texto com resposta em audio.
- Traducao PT-BR <-> EN com audio automatico do texto traduzido.
- Treino de pronuncia de palavras e frases.
- Conversa guiada por temas com correcao da resposta.
- Seletor de modelo Ollama na interface (usuario escolhe o modelo instalado).

## Requisitos

- Python 3.10+
- Windows 10/11 ou Linux
- Ollama instalado: <https://ollama.com/download>

## Setup rapido

Na raiz do projeto.

### Windows (BAT)

- `.\scripts\setup_windows.bat`

### Windows (PowerShell)

1. Permitir execucao de script na sessao atual (se necessario):
   - `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
2. Rodar setup:
   - `.\scripts\setup_windows.ps1`

### Linux (SH)

1. Dar permissao de execucao:
   - `chmod +x ./scripts/setup_linux.sh`
2. Rodar setup:
   - `./scripts/setup_linux.sh`

## Executar com 1 comando

### Windows

- `.\scripts\run_windows.bat`

### Linux

1. Dar permissao de execucao:
   - `chmod +x ./scripts/run_linux.sh`
2. Executar:
   - `./scripts/run_linux.sh`

## Execucao manual

1. Criar ambiente virtual:
   - Windows: `python -m venv .venv`
   - Linux: `python3 -m venv .venv`
2. Ativar ambiente virtual:
   - Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
   - Windows CMD: `.\.venv\Scripts\activate.bat`
   - Linux: `source .venv/bin/activate`
3. Instalar dependencias:
   - `pip install -r requirements.txt`
4. Iniciar Ollama (em outro terminal, Windows ou Linux):
   - `ollama serve`
5. Baixar um modelo (exemplo):
   - `ollama pull phi4`
6. Rodar o app:
   - `python app/main.py`

## Uso do Ollama no app

- O app usa URL padrao do Ollama local: `http://127.0.0.1:11434`.
- Ao abrir, clique em **Atualizar modelos Ollama** para listar os modelos instalados.
- Escolha o modelo no dropdown **Modelo Ollama (conversa/traducao)**.
- Funciona igual em Windows e Linux.

## Solucao de problemas

- **Status Ollama: offline**  
  Execute `ollama serve`.
- **Nenhum modelo encontrado**  
  Execute `ollama pull phi4` (ou outro modelo de sua preferencia).
- **Primeira execucao lenta**  
  O download e carregamento inicial dos modelos pode demorar alguns minutos.
