# App de treino de pronuncia (ingles)

Este app usa modelos open source do Hugging Face para:

- Gerar audio de referencia em ingles
- Receber seu audio (microfone ou upload)
- Transcrever e comparar com a frase alvo
- Dar feedback e pontuacao
- Conversar em ingles como um parceiro de conversa (texto + audio)

## Modelos usados

- ASR (speech to text): `openai/whisper-small`
- TTS (texto para fala): `facebook/mms-tts-eng`

## Como executar

1. Abra um terminal em `app/`
2. Instale dependencias:

```bash
pip install -r requirements.txt
```

3. Rode o app:

```bash
python main.py
```

4. Abra no navegador:

`http://127.0.0.1:7860`

## Fluxo de uso

### Treino de pronuncia

1. Digite uma frase em ingles.
2. Clique em **Gerar audio de referencia**.
3. Grave sua voz no microfone.
4. Clique em **Avaliar minha pronuncia**.
5. Veja transcricao, pontuacao e correcao palavra por palavra.

### Modo conversa

1. Abra a aba **Modo conversa**.
2. Fale no microfone (ou digite sua mensagem).
3. Clique em **Responder conversa**.
4. Veja a resposta em texto e ouca a resposta em audio.

## Observacoes

- Na primeira execucao, os modelos serao baixados automaticamente.
- Se tiver GPU CUDA, o app usa aceleracao automaticamente.
