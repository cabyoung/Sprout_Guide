import argparse
import queue
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd

from .config import Config
from .llm import LLM, PRESETS, make_llm
from .stt import SAMPLE_RATE, Transcriber, WakeWord
from .tts import TTS, Speaker, sentences

MAX_HISTORY_MESSAGES = 20
MIC_CHUNK_SECONDS = 0.1


class Turn:
    def __init__(self, sprout: "Sprout", user_text: str):
        self.sprout = sprout
        self.user_text = user_text
        self.reply: list[str] = []
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.started_at = time.monotonic()
        self.first_audio_at: float | None = None
        threading.Thread(target=self.run, daemon=True).start()

    def messages(self) -> list[dict]:
        system = {"role": "system", "content": self.sprout.cfg.system_prompt}
        history = self.sprout.history[-MAX_HISTORY_MESSAGES:]
        question = {"role": "user", "content": self.user_text}
        return [system, *history, question]

    def play(self, samples: np.ndarray):
        if self.first_audio_at is None:
            self.first_audio_at = time.monotonic()
            delay_ms = (self.first_audio_at - self.started_at) * 1000
            print(f"   [first audio {delay_ms:.0f} ms after you stopped]")
        self.sprout.speaker.play(samples)

    def run(self):
        tokens = self.sprout.llm.stream(self.messages())
        try:
            for sentence in sentences(tokens):
                if self.cancel.is_set():
                    break
                print(f"Sprout: {sentence}")
                self.reply.append(sentence)
                self.sprout.tts.speak(sentence, self.play, self.cancel)
        except Exception as error:
            print(f"LLM error: {error}")
            if not self.cancel.is_set():
                self.sprout.tts.speak("Sorry, something went wrong.", self.play, self.cancel)
        finally:
            tokens.close()
            self.sprout.speaker.signal_when_played(self.done)

    def stop(self):
        self.cancel.set()

    def as_history(self) -> list[dict]:
        reply = " ".join(self.reply)
        if self.cancel.is_set():
            reply += " [interrupted]"
        reply = reply.strip()
        if not reply:
            return []
        return [
            {"role": "user", "content": self.user_text},
            {"role": "assistant", "content": reply},
        ]


class Sprout:
    def __init__(self, cfg: Config, llm: LLM, text_only: bool = False):
        self.cfg = cfg
        self.llm = llm
        print("Loading models...")
        self.tts = TTS(cfg)
        self.speaker = Speaker(self.tts.sample_rate, cfg.speaker)
        if not text_only:
            self.wake_word = WakeWord(cfg)
            self.transcriber = Transcriber(cfg)
        self.history: list[dict] = []
        self.turn: Turn | None = None
        self.state = "wake"
        self.listen_until = 0.0
        rewind_chunks = round(cfg.wake_rewind / MIC_CHUNK_SECONDS)
        self.recent_audio: deque[np.ndarray] = deque(maxlen=max(rewind_chunks, 1))

    def run(self):
        mic: queue.Queue = queue.Queue()

        def on_mic_audio(indata, _frames, _time, _status):
            mic.put(indata[:, 0].copy())

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=int(MIC_CHUNK_SECONDS * SAMPLE_RATE),
            device=self.cfg.mic,
            callback=on_mic_audio,
        ):
            print(f"Ready. Say '{self.cfg.wake_phrase.lower()}'.")
            while True:
                samples = mic.get()
                self.recent_audio.append(samples)
                if self.state == "wake":
                    self.wait_for_wake_word(samples)
                elif self.state == "listen":
                    self.listen(samples)
                elif self.state == "speak":
                    self.speak(samples)

    def wait_for_wake_word(self, samples: np.ndarray):
        if self.wake_word.detect(samples):
            print("\n* wake *")
            self.start_listening(self.cfg.listen_timeout)
            self.replay_recent_audio()

    def replay_recent_audio(self):
        if self.cfg.wake_rewind > 0:
            self.transcriber.feed(np.concatenate(self.recent_audio))

    def listen(self, samples: np.ndarray):
        partial, final = self.transcriber.feed(samples)
        if partial:
            print(f"\r  you: {partial}", end="", flush=True)

        if final is not None:
            print(f"\r  you: {final}")
            if final:
                self.turn = Turn(self, final)
                self.state = "speak"
            else:
                self.state = "wake"
        elif not self.transcriber.speaking and time.monotonic() > self.listen_until:
            print("  (nothing heard)")
            self.state = "wake"

    def speak(self, samples: np.ndarray):
        if self.wake_word.detect(samples):
            print("\n* interrupted *")
            self.end_turn(interrupted=True)
            self.start_listening(self.cfg.listen_timeout)
            self.replay_recent_audio()
        elif self.turn.done.is_set():
            self.end_turn()
            if self.cfg.follow_up > 0:
                self.start_listening(self.cfg.follow_up, chime=False)
            else:
                self.state = "wake"

    def start_listening(self, timeout: float, chime: bool = True):
        if chime:
            self.chime()
        self.transcriber.reset()
        self.state = "listen"
        self.listen_until = time.monotonic() + timeout

    def end_turn(self, interrupted: bool = False):
        if interrupted:
            self.turn.stop()
            self.speaker.stop()
        self.history += self.turn.as_history()
        self.turn = None

    def close(self):
        if self.turn:
            self.turn.stop()
        self.speaker.close()

    def chime(self):
        rate = self.tts.sample_rate
        t = np.arange(int(0.12 * rate)) / rate
        tone = 0.15 * np.sin(2 * np.pi * 880 * t) * np.hanning(len(t))
        self.speaker.play(tone.astype(np.float32))

    def run_text(self):
        while True:
            try:
                text = input("\nyou> ").strip()
            except EOFError:
                return
            if text:
                self.turn = Turn(self, text)
                self.turn.done.wait()
                self.end_turn()


def parse_device(value: str | None) -> int | str | None:
    if value and value.isdigit():
        return int(value)
    return value


def main():
    parser = argparse.ArgumentParser(description="Sprout speech pipeline")
    parser.add_argument("--models", type=Path, default=Config.models)
    parser.add_argument("--provider", default="deepseek", choices=[*PRESETS, "claude", "custom"])
    parser.add_argument("--model", help="LLM model name (default depends on provider)")
    parser.add_argument("--base-url", help="OpenAI-compatible URL for --provider custom")
    parser.add_argument("--tts-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--mic", help="input device index or name")
    parser.add_argument("--speaker", help="output device index or name")
    parser.add_argument("--voice", type=int, default=Config.voice, help="kokoro speaker id")
    parser.add_argument("--follow-up", type=float, default=Config.follow_up, metavar="SECONDS")
    parser.add_argument("--text", action="store_true", help="type instead of talking")
    args = parser.parse_args()

    cfg = Config(
        models=args.models,
        tts_device=args.tts_device,
        mic=parse_device(args.mic),
        speaker=parse_device(args.speaker),
        voice=args.voice,
        follow_up=args.follow_up,
    )
    llm = make_llm(args.provider, args.model, args.base_url)
    sprout = Sprout(cfg, llm, text_only=args.text)

    try:
        if args.text:
            sprout.run_text()
        else:
            sprout.run()
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        sprout.close()


if __name__ == "__main__":
    main()
