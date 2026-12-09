from dataclasses import dataclass, field
from pathlib import Path

KWS_DIR = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
ASR_DIR = "sherpa-onnx-moonshine-base-en-quantized-2026-02-27"
TTS_DIR = "kokoro-int8-multi-lang-v1_0"

PROMPT_FILE = Path(__file__).resolve().parent.parent / "prompts" / "system.md"


@dataclass
class Config:
    models: Path = Path("models")
    tts_device: str = "cpu"
    threads: int = 4

    wake_phrase: str = "HEY SPROUT"
    wake_threshold: float = 0.25
    wake_boost: float = 1.5
    wake_rewind: float = 0.3

    endpoint_silence: float = 0.5
    listen_timeout: float = 6.0
    follow_up: float = 0.0
    partial_every: float = 0.4

    voice: int = 3
    speed: float = 1.0

    mic: int | str | None = None
    speaker: int | str | None = None

    system_prompt: str = field(default_factory=lambda: PROMPT_FILE.read_text(encoding="utf-8").strip())

    def path(self, *parts: str) -> str:
        full_path = self.models.joinpath(*parts)
        if not full_path.exists():
            raise FileNotFoundError(
                f"{full_path} is missing. Run: python scripts/download_models.py {self.models}"
            )
        return str(full_path)
