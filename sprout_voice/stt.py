from collections import deque

import numpy as np
import sentencepiece as spm
import sherpa_onnx

from .config import ASR_DIR, KWS_DIR, Config

SAMPLE_RATE = 16000
VAD_WINDOW = 512
PREROLL_WINDOWS = 10


class WakeWord:
    def __init__(self, cfg: Config):
        keywords_file = cfg.models / KWS_DIR / "sprout_keywords.txt"
        keywords_file.write_text(keyword_line(cfg) + "\n")

        model = "epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        self.kws = sherpa_onnx.KeywordSpotter(
            tokens=cfg.path(KWS_DIR, "tokens.txt"),
            encoder=cfg.path(KWS_DIR, f"encoder-{model}"),
            decoder=cfg.path(KWS_DIR, f"decoder-{model}"),
            joiner=cfg.path(KWS_DIR, f"joiner-{model}"),
            keywords_file=str(keywords_file),
            num_threads=1,
            provider="cpu",
        )
        self.stream = self.kws.create_stream()

    def detect(self, samples: np.ndarray) -> bool:
        self.stream.accept_waveform(SAMPLE_RATE, samples)
        heard = False
        while self.kws.is_ready(self.stream):
            self.kws.decode_stream(self.stream)
            if self.kws.get_result(self.stream):
                self.kws.reset_stream(self.stream)
                heard = True
        return heard


def keyword_line(cfg: Config) -> str:
    phrase = cfg.wake_phrase.upper()
    bpe = spm.SentencePieceProcessor(model_file=cfg.path(KWS_DIR, "bpe.model"))
    tokens = " ".join(bpe.encode(phrase, out_type=str))
    boost = f":{cfg.wake_boost}"
    threshold = f"#{cfg.wake_threshold}"
    label = "@" + "_".join(phrase.split())
    return f"{tokens} {boost} {threshold} {label}"


class Transcriber:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.asr = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=cfg.path(ASR_DIR, "encoder_model.ort"),
            decoder=cfg.path(ASR_DIR, "decoder_model_merged.ort"),
            tokens=cfg.path(ASR_DIR, "tokens.txt"),
            num_threads=cfg.threads,
            provider="cpu",
        )
        vad = sherpa_onnx.VadModelConfig()
        vad.silero_vad.model = cfg.path("silero_vad.onnx")
        vad.silero_vad.min_silence_duration = cfg.endpoint_silence
        vad.silero_vad.min_speech_duration = 0.2
        vad.silero_vad.max_speech_duration = 30
        vad.silero_vad.window_size = VAD_WINDOW
        vad.sample_rate = SAMPLE_RATE
        vad.num_threads = 1
        vad.provider = "cpu"
        self.vad = sherpa_onnx.VoiceActivityDetector(vad, buffer_size_in_seconds=60)
        self.reset()

    def reset(self):
        self.vad.reset()
        self.leftover = np.zeros(0, dtype=np.float32)
        self.preroll = deque(maxlen=PREROLL_WINDOWS)
        self.utterance: list[np.ndarray] = []
        self.samples_since_partial = 0

    @property
    def speaking(self) -> bool:
        return bool(self.utterance)

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self.asr.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self.asr.decode_stream(stream)
        return stream.result.text.strip()

    def feed(self, samples: np.ndarray) -> tuple[str | None, str | None]:
        self.leftover = np.concatenate([self.leftover, samples])

        while len(self.leftover) >= VAD_WINDOW:
            window = self.leftover[:VAD_WINDOW]
            self.leftover = self.leftover[VAD_WINDOW:]
            self.vad.accept_waveform(window)

            if not self.vad.empty():
                finished = np.asarray(self.vad.front.samples, dtype=np.float32)
                self.vad.pop()
                self.reset()
                return None, self.transcribe(finished)

            if self.vad.is_speech_detected():
                if not self.utterance:
                    self.utterance.extend(self.preroll)
                self.utterance.append(window)
                self.samples_since_partial += VAD_WINDOW
            else:
                self.preroll.append(window)

        if self.samples_since_partial >= self.cfg.partial_every * SAMPLE_RATE:
            self.samples_since_partial = 0
            return self.transcribe(np.concatenate(self.utterance)), None
        return None, None
