import re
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


class EnglishCoach:
    def __init__(self) -> None:
        self.asr = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-small",
            device=0 if torch.cuda.is_available() else -1,
        )
        self.tts_model = VitsModel.from_pretrained("facebook/mms-tts-eng").to(DEVICE)
        self.tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
        self.dialogue = self._load_dialogue_model()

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
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9' ]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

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
    def _fallback_dialogue(user_text: str) -> str:
        lowered = user_text.lower()
        if "hello" in lowered or "hi" in lowered:
            return "Hi! Nice to talk to you. How is your day going?"
        if "name" in lowered:
            return "I am your English speaking coach. You can call me Coach."
        if "how are you" in lowered:
            return "I am doing great. I am ready to help you practice English."
        if "weather" in lowered:
            return "I do not know your local weather, but it is always a good day to practice."
        return (
            "Great! Tell me more about that. "
            "I will keep the conversation simple so you can practice naturally."
        )

    def _generate_dialogue_reply(self, history: List[Dict[str, str]], user_text: str) -> str:
        if self.dialogue is None:
            return self._fallback_dialogue(user_text)

        recent = history[-8:]
        history_lines = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = (msg.get("content") or "").strip()
            if content:
                history_lines.append(f"{role}: {content}")
        history_text = "\n".join(history_lines)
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

    def generate_reference_audio(self, text: str):
        text = (text or "").strip()
        if not text:
            return None, "Digite uma frase em inglês para gerar o áudio de referência."

        sample_rate, audio = self._synthesize_audio(text)
        return (sample_rate, audio), "Áudio de referência gerado."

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
            return history, history, heard_text, message, None, user_text

        reply = self._generate_dialogue_reply(history, final_user_text)
        updated_history = history + [
            {"role": "user", "content": final_user_text},
            {"role": "assistant", "content": reply},
        ]
        bot_audio = self._synthesize_audio(reply)
        return updated_history, updated_history, final_user_text, reply, bot_audio, ""

    @staticmethod
    def clear_conversation():
        return [], [], "", "", None, ""


coach = EnglishCoach()


with gr.Blocks(title="Coach de Pronúncia em Inglês") as demo:
    gr.Markdown(
        """
        # Coach de Inglês (Hugging Face)
        Treine pronúncia com modelos open source:
        - **ASR:** `openai/whisper-small`
        - **TTS referência:** `facebook/mms-tts-eng`
        """
    )

    with gr.Tabs():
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

        with gr.Tab("Modo conversa"):
            gr.Markdown(
                "Converse em inglês com o coach. "
                "Você pode falar no microfone ou digitar, e o app responde em texto e áudio."
            )
            conversation_state = gr.State([])
            conversation_chat = gr.Chatbot(label="Conversa", height=340)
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
            bot_audio = gr.Audio(label="Resposta em áudio", type="numpy")

            reply_btn.click(
                fn=coach.chat_turn,
                inputs=[conversation_state, conversation_audio, conversation_text],
                outputs=[
                    conversation_state,
                    conversation_chat,
                    heard_text,
                    bot_text,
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
                    bot_audio,
                    conversation_text,
                ],
            )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
