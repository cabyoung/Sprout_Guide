# Sprout Guide

Say "hey sprout", ask something, Sprout answers.

## Mac

```
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e .
python scripts/download_models.py
```

## Windows

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e .
python scripts/download_models.py
```

## Jetson

```
sudo apt install libportaudio2
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/download_models.py
pip install "sherpa-onnx==1.12.40+cuda" -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
```

## Run

Pick one provider. Set its key, then run its command.

DeepSeek:

```
export DEEPSEEK_API_KEY=your-key
sprout-voice
```

Claude:

```
export ANTHROPIC_API_KEY=your-key
sprout-voice --provider claude
```

OpenAI:

```
export OPENAI_API_KEY=your-key
sprout-voice --provider openai --model gpt-6.1-terra
```

On Windows, set the key with `$env:ANTHROPIC_API_KEY="your-key"` instead of `export` (same for the other keys).

## Options

```
sprout-voice --text                  # type instead of talk
sprout-voice --tts-device cuda       # Jetson GPU
sprout-voice --mic 1 --speaker 2     # pick devices, list with: python -m sounddevice
sprout-voice --follow-up 5           # keep listening 5 s after each answer, no "hey sprout" needed, don't use for now before the AI responds with something it obviously can't do
sprout-voice --help
```

Add options to any provider's command, e.g. `sprout-voice --provider claude --text`.

## How listening works

- Say "hey sprout", wait for the chime, then talk.
- Stop talking for 0.5 s and Sprout answers.
- Say nothing for 6 s and it goes back to waiting for "hey sprout".
- Say "hey sprout" while it's talking to cut it off.

Change these in `sprout_voice/config.py` (`endpoint_silence`, `listen_timeout`).

## Prompt

Edit `prompts/system.md`. It's loaded each time Sprout starts.
