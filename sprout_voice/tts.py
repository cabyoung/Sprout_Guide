import queue
import re
import threading
from typing import Callable, Iterable, Iterator

import numpy as np
import sherpa_onnx
import sounddevice as sd

from .config import TTS_DIR, Config

SENTENCE_END = re.compile(r"[.!?;:]+[\"')\]]*\s|\n")
COMMA = re.compile(r",\s")
MARKDOWN = re.compile(r"[*_#`>~]|\[|\]\([^)]*\)")

KEEP_GENERATING = 1
STOP_GENERATING = 0


def sentences(tokens: Iterable[str], first_limit: int = 20, later_limit: int = 80) -> Iterator[str]:
    buffer = ""
    limit = first_limit
    for token in tokens:
        buffer += token
        while (end := find_break(buffer, limit)) is not None:
            chunk, buffer = clean(buffer[:end]), buffer[end:]
            if chunk:
                limit = later_limit
                yield chunk
    if chunk := clean(buffer):
        yield chunk


def find_break(text: str, limit: int) -> int | None:
    sentence_end = SENTENCE_END.search(text)
    if sentence_end:
        return sentence_end.end()
    if len(text) > limit:
        commas = list(COMMA.finditer(text))
        if commas:
            return commas[-1].end()
    return None


def clean(text: str) -> str:
    return " ".join(MARKDOWN.sub("", text).split())


class TTS:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        model = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=cfg.path(TTS_DIR, "model.int8.onnx"),
                voices=cfg.path(TTS_DIR, "voices.bin"),
                tokens=cfg.path(TTS_DIR, "tokens.txt"),
                data_dir=cfg.path(TTS_DIR, "espeak-ng-data"),
                lexicon=cfg.path(TTS_DIR, "lexicon-us-en.txt"),
            ),
            num_threads=cfg.threads,
            provider=cfg.tts_device,
        )
        self.tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))
        self.sample_rate = self.tts.sample_rate
        self.warm_up()

    def warm_up(self):
        self.tts.generate("Hi.", sid=self.cfg.voice)

    def speak(self, text: str, on_audio: Callable[[np.ndarray], None], cancel: threading.Event):
        got_audio = False

        def on_chunk(samples, _progress):
            nonlocal got_audio
            if cancel.is_set():
                return STOP_GENERATING
            got_audio = True
            on_audio(np.array(samples, dtype=np.float32))
            return KEEP_GENERATING

        result = self.tts.generate(text, sid=self.cfg.voice, speed=self.cfg.speed, callback=on_chunk)
        if not got_audio and not cancel.is_set() and len(result.samples):
            on_audio(np.array(result.samples, dtype=np.float32))


class Speaker:
    BLOCK_SIZE = 1024

    def __init__(self, sample_rate: int, device=None):
        self.sample_rate = sample_rate
        self.device = device
        self.queue: queue.Queue = queue.Queue()
        self.generation = 0
        self.thread = threading.Thread(target=self.play_forever, daemon=True)
        self.thread.start()

    def play(self, samples: np.ndarray):
        self.queue.put((self.generation, samples))

    def signal_when_played(self, event: threading.Event):
        self.queue.put((self.generation, event))

    def stop(self):
        self.generation += 1

    def close(self):
        self.stop()
        self.queue.put((self.generation, None))
        self.thread.join(timeout=2)

    def play_forever(self):
        with sd.OutputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32", device=self.device
        ) as out:
            while True:
                generation, item = self.queue.get()
                if item is None:
                    return
                if isinstance(item, threading.Event):
                    item.set()
                    continue
                for start in range(0, len(item), self.BLOCK_SIZE):
                    if generation != self.generation:
                        break
                    out.write(item[start : start + self.BLOCK_SIZE])
