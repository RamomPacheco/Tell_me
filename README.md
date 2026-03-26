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
- Windows 10/11
- Ollama instalado: <https://ollama.com/download>

## Setup rapido (Windows PowerShell)

Na raiz do projeto:

1. Permitir execucao de script na sessao atual (se necessario):
   - `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
2. Rodar setup automatico:
   - `.\scripts\setup_windows.ps1`

## Execucao manual

1. Criar ambiente virtual:
   - `python -m venv .venv`
2. Ativar ambiente virtual:
   - `.\.venv\Scripts\Activate.ps1`
3. Instalar dependencias:
   - `pip install -r requirements.txt`
4. Iniciar Ollama (em outro terminal):
   - `ollama serve`
5. Baixar um modelo (exemplo):
   - `ollama pull phi4`
6. Rodar o app:
   - `python app/main.py`

## Uso do Ollama no app

- O app usa URL padrao do Ollama local: `http://127.0.0.1:11434`.
- Ao abrir, clique em **Atualizar modelos Ollama** para listar os modelos instalados.
- Escolha o modelo no dropdown **Modelo Ollama (conversa/traducao)**.

## Solucao de problemas

- **Status Ollama: offline**  
  Execute `ollama serve`.
- **Nenhum modelo encontrado**  
  Execute `ollama pull phi4` (ou outro modelo de sua preferencia).
- **Primeira execucao lenta**  
  O download e carregamento inicial dos modelos pode demorar alguns minutos.
