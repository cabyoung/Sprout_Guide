import sys
import tarfile
import urllib.request
from pathlib import Path

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
MODELS = [
    ("kws-models", "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"),
    ("asr-models", "sherpa-onnx-moonshine-base-en-quantized-2026-02-27"),
    ("tts-models", "kokoro-int8-multi-lang-v1_0"),
]


def download_model(models_dir: Path, release: str, name: str):
    if (models_dir / name).is_dir():
        print(f"have {name}")
        return
    print(f"downloading {name}")
    archive = models_dir / f"{name}.tar.bz2"
    urllib.request.urlretrieve(f"{RELEASES}/{release}/{name}.tar.bz2", archive)
    with tarfile.open(archive) as tar:
        tar.extractall(models_dir, filter="data")
    archive.unlink()


def download_vad(models_dir: Path):
    vad = models_dir / "silero_vad.onnx"
    if vad.exists():
        print("have silero_vad.onnx")
        return
    print("downloading silero_vad.onnx")
    urllib.request.urlretrieve(f"{RELEASES}/asr-models/silero_vad.onnx", vad)


def main():
    models_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    for release, name in MODELS:
        download_model(models_dir, release, name)
    download_vad(models_dir)
    print(f"models ready in {models_dir.resolve()}")


if __name__ == "__main__":
    main()
