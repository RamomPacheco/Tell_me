import re
import json
import urllib.request
import urllib.error
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional

import gradio as gr
import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel, pipeline


DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
AUDIO_DIR = Path("outputs")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
REFERENCE_AUDIO_PATH = AUDIO_DIR / "reference_pronunciation.wav"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
DEFAULT_OLLAMA_MODEL = "phi4"


class EnglishCoach:
    def __init__(self) -> None:
        self.ollama_model = DEFAULT_OLLAMA_MODEL
        self.asr = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-small",
            device=0 if torch.cuda.is_available() else -1,
        )
        self.tts_model = VitsModel.from_pretrained("facebook/mms-tts-eng").to(DEVICE)
        self.tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
        self.dialogue = self._load_dialogue_model()
        self.translator_pt_en, self.translator_en_pt = self._load_translation_models()

    def _ask_ollama(self, prompt: str, temperature: float = 0.7) -> str:
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                body = response.read().decode("utf-8")
            parsed = json.loads(body)
            return (parsed.get("response", "") or "").strip()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return ""

    def list_ollama_models(self):
        try:
            req = urllib.request.Request(OLLAMA_TAGS_URL, method="GET")
            with urllib.request.urlopen(req, timeout=20) as response:
                body = response.read().decode("utf-8")
            parsed = json.loads(body)
            models = parsed.get("models", []) or []
            names = [m.get("name", "").strip() for m in models if m.get("name")]
            names = [n for n in names if n]
            if not names:
                return [], "Ollama conectado, mas nenhum modelo encontrado. Rode: ollama pull phi4"
            if self.ollama_model not in names:
                self.ollama_model = names[0]
            return names, f"Ollama online. {len(names)} modelo(s) disponível(is)."
        except Exception:
            return [], "Ollama offline. Inicie com: ollama serve"

    def refresh_ollama_models(self):
        models, status = self.list_ollama_models()
        selected = self.ollama_model if self.ollama_model in models else (models[0] if models else None)
        return gr.update(choices=models, value=selected), status

    def set_ollama_model(self, model_name: str):
        model_name = (model_name or "").strip()
        if not model_name:
            return "Selecione um modelo Ollama."
        self.ollama_model = model_name
        return f"Modelo ativo: {self.ollama_model}"

    @staticmethod
    def _load_dialogue_model():
        try:
            return pipeline(
                "text2text-generation",
                model="google/flan-t5-base",
                device=0 if torch.cuda.is_available() else -1,
            )
        except Exception:
            return None

    @staticmethod
    def _load_translation_models():
        device = 0 if torch.cuda.is_available() else -1
        pt_en = None
        en_pt = None

        # Tenta modelos mais diretos primeiro e, se falhar, usa os modelos ROMANCE.
        pt_en_candidates = [
            "Helsinki-NLP/opus-mt-pt-en",
            "Helsinki-NLP/opus-mt-ROMANCE-en",
        ]
        en_pt_candidates = [
            "Helsinki-NLP/opus-mt-en-pt",
            "Helsinki-NLP/opus-mt-en-ROMANCE",
        ]

        for model_name in pt_en_candidates:
            try:
                pt_en = pipeline("translation", model=model_name, device=device)
                break
            except Exception:
                continue

        for model_name in en_pt_candidates:
            try:
                en_pt = pipeline("translation", model=model_name, device=device)
                break
            except Exception:
                continue

        return pt_en, en_pt

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9' ]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    @staticmethod
    def _looks_like_portuguese(text: str) -> bool:
        lowered = (text or "").lower()
        if re.search(r"[ãõáéíóúâêôàç]", lowered):
            return True
        pt_markers = {
            "você",
            "voce",
            "estou",
            "quero",
            "como",
            "para",
            "com",
            "uma",
            "não",
            "nao",
            "falar",
            "inglês",
            "ingles",
        }
        tokens = set(re.findall(r"[a-zA-ZÀ-ÿ']+", lowered))
        return len(tokens.intersection(pt_markers)) >= 1

    def _translate_text(self, text: str, direction: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        # Prioriza Ollama (phi4) para melhor qualidade em conversa PT/EN.
        if direction == "pt-en":
            ollama_prompt = (
                "Translate the following text from Brazilian Portuguese to natural English. "
                "Return only the translated text, without explanations.\n\n"
                f"Text: {text}"
            )
            translated = self._ask_ollama(ollama_prompt, temperature=0.2)
            if translated:
                return translated
        elif direction == "en-pt":
            ollama_prompt = (
                "Traduza o texto a seguir do ingles para portugues brasileiro natural. "
                "Retorne somente a traducao, sem explicacoes.\n\n"
                f"Texto: {text}"
            )
            translated = self._ask_ollama(ollama_prompt, temperature=0.2)
            if translated:
                return translated

        # Se o carregamento inicial falhou (ex.: sem internet no primeiro start),
        # tenta recarregar aqui sob demanda.
        if direction == "pt-en" and self.translator_pt_en is None:
            self.translator_pt_en, _ = self._load_translation_models()
        if direction == "en-pt" and self.translator_en_pt is None:
            _, self.translator_en_pt = self._load_translation_models()
        try:
            if direction == "pt-en" and self.translator_pt_en is not None:
                result = self.translator_pt_en(text, max_length=256)
                return (result[0].get("translation_text", "") or "").strip()
            if direction == "en-pt" and self.translator_en_pt is not None:
                result = self.translator_en_pt(text, max_length=256)
                return (result[0].get("translation_text", "") or "").strip()
        except Exception:
            return ""
        return ""

    @staticmethod
    def _word_feedback(target: str, spoken: str) -> str:
        target_words = target.split()
        spoken_words = spoken.split()

        used = set()
        lines = []
        correct = 0

        for tw in target_words:
            best_idx = None
            best_score = 0.0

            for idx, sw in enumerate(spoken_words):
                if idx in used:
                    continue
                score = SequenceMatcher(None, tw, sw).ratio()
                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx is not None and best_score >= 0.75:
                used.add(best_idx)
                correct += 1
                lines.append(f"- {tw} -> OK")
            elif best_idx is not None and best_score >= 0.45:
                used.add(best_idx)
                lines.append(f"- {tw} -> quase ({spoken_words[best_idx]})")
            else:
                lines.append(f"- {tw} -> faltando")

        accuracy = 100.0 * correct / max(len(target_words), 1)
        return accuracy, "\n".join(lines)

    def _synthesize_audio(self, text: str):
        inputs = self.tts_tokenizer(text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            waveform = self.tts_model(**inputs).waveform

        audio = waveform.squeeze().detach().cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32)
        sample_rate = int(self.tts_model.config.sampling_rate)
        return sample_rate, audio

    @staticmethod
    def _fallback_dialogue(_user_text: str) -> str:
        return (
            "I could not generate a full response right now, but I am still here with you. "
            "Please try again and I will continue our conversation."
        )

    def _generate_dialogue_reply(self, history: List[Dict[str, str]], user_text: str) -> str:
        recent = history[-8:]
        history_lines = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = (msg.get("content") or "").strip()
            if content:
                history_lines.append(f"{role}: {content}")
        history_text = "\n".join(history_lines)

        ollama_prompt = (
            "You are a friendly English conversation partner for language learners. "
            "Keep replies short, natural, and engaging (1-2 sentences).\n\n"
            f"{history_text}\n"
            f"User: {user_text}\n"
            "Assistant:"
        )
        ollama_reply = self._ask_ollama(ollama_prompt, temperature=0.8)
        if ollama_reply:
            return ollama_reply

        if self.dialogue is None:
            return self._fallback_dialogue(user_text)

        prompt = (
            "You are a friendly English conversation partner. "
            "Keep answers short, natural, and easy for English learners (1 to 2 sentences).\n\n"
            f"{history_text}\n"
            f"User: {user_text}\n"
            "Assistant:"
        )
        try:
            result = self.dialogue(
                prompt,
                max_new_tokens=70,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
            )
            generated = (result[0].get("generated_text", "") or "").strip()
            return generated or self._fallback_dialogue(user_text)
        except Exception:
            return self._fallback_dialogue(user_text)

    def _generate_speaking_feedback(self, user_text: str) -> str:
        user_text = (user_text or "").strip()
        if not user_text:
            return ""

        ollama_prompt = (
            "You are an English speaking coach.\n"
            "Return exactly 2 lines:\n"
            "Line 1 starts with 'Correction:' and rewrites the sentence in better English.\n"
            "Line 2 starts with 'Tip:' and gives one short speaking tip.\n\n"
            f"Student sentence: {user_text}"
        )
        ollama_feedback = self._ask_ollama(ollama_prompt, temperature=0.5)
        if "Correction:" in ollama_feedback and "Tip:" in ollama_feedback:
            return ollama_feedback

        if self.dialogue is None:
            return (
                "Coach tip: Great effort. Try adding more details in your next sentence "
                "and check verb tense consistency."
            )

        prompt = (
            "You are an English speaking coach. "
            "Provide short feedback for an English learner in exactly 2 lines.\n"
            "Line 1 starts with 'Correction:' and gives an improved version.\n"
            "Line 2 starts with 'Tip:' and gives one practical speaking tip.\n\n"
            f"Student sentence: {user_text}"
        )
        try:
            result = self.dialogue(
                prompt,
                max_new_tokens=80,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
            feedback = (result[0].get("generated_text", "") or "").strip()
            if "Correction:" in feedback and "Tip:" in feedback:
                return feedback
        except Exception:
            pass

        return (
            f"Correction: {user_text}\n"
            "Tip: Try speaking in short sentences first, then add one extra detail."
        )

    def _pronunciation_hint_ptbr(self, word_or_phrase: str) -> str:
        text = (word_or_phrase or "").strip()
        if not text:
            return "Digite uma palavra ou frase em inglês."

        ollama_prompt = (
            "Voce e professor de pronuncia de ingles para brasileiros.\n"
            "Responda em portugues brasileiro com no maximo 4 linhas.\n"
            "Inclua: aproximacao fonetica para brasileiro + 2 dicas praticas.\n\n"
            f"Palavra/frase: {text}"
        )
        ollama_hint = self._ask_ollama(ollama_prompt, temperature=0.6)
        if ollama_hint:
            return ollama_hint

        if self.dialogue is None:
            return (
                "Dica: fale devagar, separando em sílabas e prestando atenção no som das vogais."
            )

        prompt = (
            "Voce e um professor de pronuncia de ingles para brasileiros. "
            "Explique em portugues brasileiro, de forma curta, como pronunciar a palavra/frase em ingles. "
            "Traga 2 dicas praticas e uma aproximacao fonetica para brasileiro.\n\n"
            f"Texto em ingles: {text}"
        )
        try:
            result = self.dialogue(
                prompt,
                max_new_tokens=90,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
            hint = (result[0].get("generated_text", "") or "").strip()
            return hint or "Nao consegui gerar a dica agora. Tente novamente."
        except Exception:
            return "Nao consegui gerar a dica agora. Tente novamente."

    def generate_reference_audio(self, text: str):
        text = (text or "").strip()
        if not text:
            return None, "Digite uma frase em inglês para gerar o áudio de referência."

        sample_rate, audio = self._synthesize_audio(text)
        return (sample_rate, audio), "Áudio de referência gerado."

    def teach_pronunciation(self, word_or_phrase: str):
        text = (word_or_phrase or "").strip()
        if not text:
            return "Digite uma palavra ou frase em inglês.", None, ""

        sample_rate, audio = self._synthesize_audio(text)
        hint = self._pronunciation_hint_ptbr(text)
        return "Áudio e dica de pronúncia gerados.", (sample_rate, audio), hint

    def translate_text(self, text: str, direction: str):
        text = (text or "").strip()
        if not text:
            return "", "Digite um texto para traduzir.", None

        translated = self._translate_text(text, direction)
        if translated:
            try:
                translated_audio = self._synthesize_audio(translated)
            except Exception:
                translated_audio = None
            return translated, "Tradução concluída.", translated_audio

        return (
            "",
            "Não foi possível traduzir agora. Verifique conexão para baixar o modelo na primeira execução e tente novamente.",
            None,
        )

    @staticmethod
    def _theme_fallback(theme: str):
        base = {
            "Travel": (
                "Where are you traveling from?",
                [
                    ("I have a reservation.", "Ai rév a re-zehr-VEI-shen"),
                    ("Could you help me, please?", "Cud iú help mi, pliiz"),
                    ("How much is the ticket?", "Ráu match iz dê tí-ket"),
                ],
            ),
            "Work": (
                "Can you tell me about your experience?",
                [
                    ("I am responsible for this project.", "Ai em ris-PON-sabol for dís PRO-djekt"),
                    ("Could we schedule a meeting?", "Cud ui SKE-djul a MÍ-rin"),
                    ("I will send you an update.", "Ai uil send iu en ÂP-deit"),
                ],
            ),
            "Daily routine": (
                "What do you usually do in the morning?",
                [
                    ("I wake up at seven.", "Ai uêik âp ét SÉ-ven"),
                    ("I go to work by bus.", "Ai gou tu uârk bai bas"),
                    ("I cook dinner at home.", "Ai cuk DÍ-ner ét rôm"),
                ],
            ),
        }
        return base.get(theme, base["Daily routine"])

    def generate_theme_lesson(self, theme: str, level: str):
        prompt = (
            "Você é um professor de inglês para brasileiros.\n"
            "Crie um mini treino de conversa por tema.\n"
            "Responda exatamente neste formato:\n"
            "QUESTION: <uma pergunta em inglês sobre o tema>\n"
            "PHRASE1: <frase útil em inglês> | <pronúncia aproximada para brasileiro>\n"
            "PHRASE2: <frase útil em inglês> | <pronúncia aproximada para brasileiro>\n"
            "PHRASE3: <frase útil em inglês> | <pronúncia aproximada para brasileiro>\n"
            "HOW_TO_REPLY_PT: <explique em português como responder bem, de forma curta>\n"
            f"Tema: {theme}\nNível: {level}"
        )
        content = self._ask_ollama(prompt, temperature=0.5)

        question = ""
        phrases = []
        how_to_reply = ""
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("QUESTION:"):
                question = line.replace("QUESTION:", "", 1).strip()
            elif line.startswith("PHRASE"):
                part = line.split(":", 1)[-1].strip()
                if "|" in part:
                    en, pron = part.split("|", 1)
                    phrases.append((en.strip(), pron.strip()))
            elif line.startswith("HOW_TO_REPLY_PT:"):
                how_to_reply = line.replace("HOW_TO_REPLY_PT:", "", 1).strip()

        if not question or len(phrases) < 2 or not how_to_reply:
            question, phrases = self._theme_fallback(theme)
            how_to_reply = (
                "Estrutura simples: responda com 1 frase direta + 1 detalhe extra. "
                "Exemplo: resposta principal e depois motivo/opinião."
            )

        phrases_text = "\n".join(
            [f"- {en}\n  Pronúncia: {pron}" for en, pron in phrases]
        )
        model_answer = (
            f"Pergunta simulada: {question}\n\n"
            "Como responder melhor:\n"
            f"{how_to_reply}\n\n"
            "Frases úteis:\n"
            f"{phrases_text}"
        )
        first_audio = self._synthesize_audio(phrases[0][0]) if phrases else None
        return question, model_answer, first_audio, "Treino por tema gerado."

    def evaluate_theme_reply(self, theme: str, question: str, user_audio, user_text: str):
        typed = (user_text or "").strip()
        heard = ""
        if user_audio is not None:
            pred = self.asr(user_audio, generate_kwargs={"language": "english", "task": "transcribe"})
            heard = (pred.get("text", "") or "").strip()
        final_text = typed or heard
        if not final_text:
            return "", "Envie uma resposta em áudio ou texto para eu corrigir.", "", None

        if self._looks_like_portuguese(final_text):
            translated = self._translate_text(final_text, "pt-en")
            if translated:
                final_text = translated

        prompt = (
            "You are an English coach. Evaluate the student's answer for the theme conversation.\n"
            "Return exactly:\n"
            "Correction: <improved student answer in English>\n"
            "TipPT: <dica curta em português brasileiro para responder melhor>\n"
            f"Theme: {theme}\n"
            f"Question: {question}\n"
            f"Student answer: {final_text}"
        )
        feedback = self._ask_ollama(prompt, temperature=0.4)
        if not feedback:
            feedback = (
                f"Correction: {final_text}\n"
                "TipPT: Responda com uma frase curta e acrescente um detalhe para soar natural."
            )

        correction = final_text
        tip = "Tente manter frases curtas."
        for line in feedback.splitlines():
            line = line.strip()
            if line.startswith("Correction:"):
                correction = line.replace("Correction:", "", 1).strip() or correction
            if line.startswith("TipPT:"):
                tip = line.replace("TipPT:", "", 1).strip() or tip

        corr_audio = self._synthesize_audio(correction)
        return heard or typed, tip, correction, corr_audio

    def evaluate_pronunciation(self, target_text: str, user_audio):
        target_text = (target_text or "").strip()
        if not target_text:
            return "Defina primeiro a frase de treino em inglês.", "", 0.0, ""
        if user_audio is None:
            return "Grave ou envie seu áudio para receber correção.", "", 0.0, ""

        prediction = self.asr(
            user_audio,
            generate_kwargs={"language": "english", "task": "transcribe"},
        )
        transcript = prediction.get("text", "").strip()

        target_norm = self._normalize(target_text)
        transcript_norm = self._normalize(transcript)

        similarity = SequenceMatcher(None, target_norm, transcript_norm).ratio() * 100
        word_accuracy, details = self._word_feedback(target_norm, transcript_norm)

        if similarity >= 90:
            status = "Excelente pronúncia e ritmo."
        elif similarity >= 75:
            status = "Boa pronúncia. Ajuste pequenas partes."
        elif similarity >= 55:
            status = "Intermediário. Treine novamente com foco em clareza."
        else:
            status = "Iniciante. Repita devagar, palavra por palavra."

        tips = (
            "Dicas:\n"
            "- Grave em local silencioso.\n"
            "- Fale mais devagar na primeira tentativa.\n"
            "- Compare sua gravação com o áudio de referência antes de repetir.\n"
        )

        report = (
            f"Status: {status}\n"
            f"Similaridade geral: {similarity:.1f}%\n"
            f"Acurácia de palavras: {word_accuracy:.1f}%\n\n"
            f"{tips}"
        )

        return report, transcript, float(similarity), details

    def chat_turn(
        self,
        history: Optional[List[Dict[str, str]]],
        user_audio,
        user_text: str,
        level: str,
        topic: str,
    ):
        history = history or []
        typed_text = (user_text or "").strip()
        heard_text = ""

        if user_audio is not None:
            prediction = self.asr(
                user_audio,
                generate_kwargs={"language": "english", "task": "transcribe"},
            )
            heard_text = (prediction.get("text", "") or "").strip()

        final_user_text = typed_text or heard_text
        if not final_user_text:
            message = "Please say something (or type a message) so we can continue the conversation."
            return history, history, heard_text, message, "", None, user_text

        is_pt = self._looks_like_portuguese(final_user_text)
        user_in_english = self._translate_text(final_user_text, "pt-en") if is_pt else final_user_text
        if not user_in_english:
            user_in_english = final_user_text

        guided_input = (
            f"[Level: {level}] [Topic: {topic}] {user_in_english}"
            if topic and topic != "Free conversation"
            else f"[Level: {level}] {user_in_english}"
        )
        reply_en = self._generate_dialogue_reply(history, guided_input)
        reply = self._translate_text(reply_en, "en-pt") if is_pt else reply_en
        if not reply:
            reply = reply_en
        speaking_feedback = self._generate_speaking_feedback(final_user_text)
        updated_history = history + [
            {"role": "user", "content": final_user_text},
            {"role": "assistant", "content": reply},
        ]
        bot_audio = self._synthesize_audio(reply_en if reply_en else reply)
        return updated_history, updated_history, final_user_text, reply, speaking_feedback, bot_audio, ""

    @staticmethod
    def clear_conversation():
        return [], [], "", "", "", None, ""


coach = EnglishCoach()


with gr.Blocks(title="Coach de Pronúncia em Inglês") as demo:
    gr.Markdown(
        """
        # Coach de Inglês (Hugging Face)
        Treine pronúncia com modelos open source:
        - **ASR:** `openai/whisper-small`
        - **TTS referência:** `facebook/mms-tts-eng`
        - **Conversa e tradução:** `Ollama (phi4)` quando disponível localmente
        """
    )

    with gr.Row():
        ollama_model_selector = gr.Dropdown(
            choices=[],
            value=None,
            label="Modelo Ollama (conversa/tradução)",
        )
        ollama_refresh_btn = gr.Button("Atualizar modelos Ollama")
    ollama_status = gr.Textbox(label="Status Ollama", interactive=False)

    with gr.Tabs():
        with gr.Tab("Pronúncia de palavras"):
            gr.Markdown(
                "Digite uma palavra ou frase em inglês para receber áudio de referência e dica em português."
            )
            pronunciation_text = gr.Textbox(
                label="Palavra/frase em inglês",
                placeholder="Ex: Thought, Through, Comfortable",
                lines=2,
            )
            pronunciation_btn = gr.Button("Ensinar pronúncia")
            pronunciation_status = gr.Textbox(label="Status", interactive=False)
            pronunciation_audio = gr.Audio(label="Áudio de pronúncia", type="numpy")
            pronunciation_hint = gr.Textbox(label="Dica em português", lines=5, interactive=False)

            pronunciation_btn.click(
                fn=coach.teach_pronunciation,
                inputs=[pronunciation_text],
                outputs=[pronunciation_status, pronunciation_audio, pronunciation_hint],
            )

            pronunciation_text.submit(
                fn=coach.teach_pronunciation,
                inputs=[pronunciation_text],
                outputs=[pronunciation_status, pronunciation_audio, pronunciation_hint],
            )

        with gr.Tab("Tradução PT <-> EN"):
            gr.Markdown(
                "Traduza textos entre português brasileiro e inglês com modelos locais."
            )
            translation_text = gr.Textbox(
                label="Texto",
                placeholder="Ex: Quero melhorar minha conversação em inglês.",
                lines=4,
            )
            translation_direction = gr.Radio(
                choices=[
                    ("Português -> Inglês", "pt-en"),
                    ("English -> Portuguese", "en-pt"),
                ],
                value="pt-en",
                label="Direção da tradução",
            )
            translation_btn = gr.Button("Traduzir")
            translation_result = gr.Textbox(label="Tradução", lines=4, interactive=False)
            translation_status = gr.Textbox(label="Status", interactive=False)
            translation_audio = gr.Audio(label="Áudio do texto traduzido", type="numpy")

            translation_btn.click(
                fn=coach.translate_text,
                inputs=[translation_text, translation_direction],
                outputs=[translation_result, translation_status, translation_audio],
            )

            translation_text.submit(
                fn=coach.translate_text,
                inputs=[translation_text, translation_direction],
                outputs=[translation_result, translation_status, translation_audio],
            )

        with gr.Tab("Treino de pronúncia"):
            with gr.Row():
                target_text = gr.Textbox(
                    label="Frase-alvo (em inglês)",
                    placeholder="Ex: I would like a cup of coffee, please.",
                    lines=2,
                )
                generate_btn = gr.Button("Gerar áudio de referência")

            reference_audio = gr.Audio(label="Pronúncia de referência", type="numpy")
            generation_status = gr.Textbox(label="Status", interactive=False)

            generate_btn.click(
                fn=coach.generate_reference_audio,
                inputs=[target_text],
                outputs=[reference_audio, generation_status],
            )

            user_audio = gr.Audio(
                label="Sua tentativa (grave ou envie um .wav/.mp3)",
                type="filepath",
                sources=["upload", "microphone"],
            )
            evaluate_btn = gr.Button("Avaliar minha pronúncia")

            feedback = gr.Textbox(label="Feedback", lines=8, interactive=False)
            transcript = gr.Textbox(label="Transcrição do seu áudio", lines=2, interactive=False)
            score = gr.Slider(label="Pontuação (%)", minimum=0, maximum=100, step=0.1)
            details = gr.Textbox(label="Correção palavra por palavra", lines=10, interactive=False)

            evaluate_btn.click(
                fn=coach.evaluate_pronunciation,
                inputs=[target_text, user_audio],
                outputs=[feedback, transcript, score, details],
            )

        with gr.Tab("Conversa por temas"):
            gr.Markdown(
                "Escolha um tema e receba uma pergunta, frases com pronúncia e treino de resposta."
            )
            with gr.Row():
                themed_level = gr.Dropdown(
                    choices=["Beginner", "Intermediate", "Advanced"],
                    value="Beginner",
                    label="Nível",
                )
                themed_topic = gr.Dropdown(
                    choices=["Travel", "Work", "Daily routine", "Food and restaurants", "Interviews"],
                    value="Travel",
                    label="Tema",
                )
            themed_generate_btn = gr.Button("Gerar treino do tema")
            themed_question = gr.Textbox(label="Pergunta do tema (em inglês)", lines=2)
            themed_guide = gr.Textbox(label="Guia de frases e como responder", lines=10, interactive=False)
            themed_phrase_audio = gr.Audio(
                label="Áudio de frase para treinar pronúncia",
                type="numpy",
            )
            themed_status = gr.Textbox(label="Status", interactive=False)

            themed_generate_btn.click(
                fn=coach.generate_theme_lesson,
                inputs=[themed_topic, themed_level],
                outputs=[themed_question, themed_guide, themed_phrase_audio, themed_status],
            )

            gr.Markdown("Agora responda a pergunta do tema com áudio ou texto para receber correção.")
            themed_user_audio = gr.Audio(
                label="Sua resposta (áudio)",
                type="filepath",
                sources=["upload", "microphone"],
            )
            themed_user_text = gr.Textbox(
                label="Ou digite sua resposta",
                placeholder="Ex: I usually travel with my family...",
                lines=2,
            )
            themed_eval_btn = gr.Button("Corrigir minha resposta")
            themed_heard = gr.Textbox(label="Sua resposta reconhecida", lines=2, interactive=False)
            themed_tip = gr.Textbox(label="Dica em português", lines=3, interactive=False)
            themed_correction = gr.Textbox(label="Resposta corrigida (inglês)", lines=3, interactive=False)
            themed_correction_audio = gr.Audio(label="Áudio da resposta corrigida", type="numpy")

            themed_eval_btn.click(
                fn=coach.evaluate_theme_reply,
                inputs=[themed_topic, themed_question, themed_user_audio, themed_user_text],
                outputs=[themed_heard, themed_tip, themed_correction, themed_correction_audio],
            )

            themed_user_audio.change(
                fn=coach.evaluate_theme_reply,
                inputs=[themed_topic, themed_question, themed_user_audio, themed_user_text],
                outputs=[themed_heard, themed_tip, themed_correction, themed_correction_audio],
            )

            themed_user_text.submit(
                fn=coach.evaluate_theme_reply,
                inputs=[themed_topic, themed_question, themed_user_audio, themed_user_text],
                outputs=[themed_heard, themed_tip, themed_correction, themed_correction_audio],
            )

        with gr.Tab("Modo conversa"):
            gr.Markdown(
                "Converse em inglês com o coach. "
                "Você pode falar no microfone ou digitar, e o app responde em texto e áudio.\n\n"
                "Agora o modo conversa inclui correção curta da sua frase em cada turno."
            )
            conversation_state = gr.State([])
            conversation_chat = gr.Chatbot(label="Conversa", height=340)
            with gr.Row():
                level = gr.Dropdown(
                    choices=["Beginner", "Intermediate", "Advanced"],
                    value="Beginner",
                    label="Nível",
                )
                topic = gr.Dropdown(
                    choices=[
                        "Free conversation",
                        "Travel",
                        "Work",
                        "Daily routine",
                        "Food and restaurants",
                        "Interviews",
                    ],
                    value="Free conversation",
                    label="Tema",
                )
            conversation_audio = gr.Audio(
                label="Sua fala para conversa",
                type="filepath",
                sources=["upload", "microphone"],
            )
            conversation_text = gr.Textbox(
                label="Ou digite sua mensagem (opcional)",
                placeholder="Ex: Hi! How was your day?",
                lines=2,
            )
            with gr.Row():
                reply_btn = gr.Button("Responder conversa")
                clear_btn = gr.Button("Limpar conversa")

            heard_text = gr.Textbox(label="O que você disse", lines=2, interactive=False)
            bot_text = gr.Textbox(label="Resposta do coach", lines=3, interactive=False)
            coach_feedback = gr.Textbox(
                label="Correção e dica de speaking",
                lines=4,
                interactive=False,
            )
            bot_audio = gr.Audio(label="Resposta em áudio", type="numpy")

            reply_btn.click(
                fn=coach.chat_turn,
                inputs=[conversation_state, conversation_audio, conversation_text, level, topic],
                outputs=[
                    conversation_state,
                    conversation_chat,
                    heard_text,
                    bot_text,
                    coach_feedback,
                    bot_audio,
                    conversation_text,
                ],
            )

            conversation_audio.change(
                fn=coach.chat_turn,
                inputs=[conversation_state, conversation_audio, conversation_text, level, topic],
                outputs=[
                    conversation_state,
                    conversation_chat,
                    heard_text,
                    bot_text,
                    coach_feedback,
                    bot_audio,
                    conversation_text,
                ],
            )

            conversation_text.submit(
                fn=coach.chat_turn,
                inputs=[conversation_state, conversation_audio, conversation_text, level, topic],
                outputs=[
                    conversation_state,
                    conversation_chat,
                    heard_text,
                    bot_text,
                    coach_feedback,
                    bot_audio,
                    conversation_text,
                ],
            )

            clear_btn.click(
                fn=coach.clear_conversation,
                inputs=[],
                outputs=[
                    conversation_state,
                    conversation_chat,
                    heard_text,
                    bot_text,
                    coach_feedback,
                    bot_audio,
                    conversation_text,
                ],
            )

    demo.load(
        fn=coach.refresh_ollama_models,
        inputs=[],
        outputs=[ollama_model_selector, ollama_status],
    )
    ollama_refresh_btn.click(
        fn=coach.refresh_ollama_models,
        inputs=[],
        outputs=[ollama_model_selector, ollama_status],
    )
    ollama_model_selector.change(
        fn=coach.set_ollama_model,
        inputs=[ollama_model_selector],
        outputs=[ollama_status],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
