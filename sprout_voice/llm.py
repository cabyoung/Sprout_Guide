import os
from typing import Iterator, Protocol

from openai import OpenAI

PRESETS = {
    "deepseek": ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-6.1-terra", "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "deepseek/deepseek-chat", "OPENROUTER_API_KEY"),
}


class LLM(Protocol):
    def stream(self, messages: list[dict]) -> Iterator[str]: ...


class OpenAICompatible:
    def __init__(self, base_url: str, model: str, api_key: str | None = None):
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=30)
        self.model = model

    def stream(self, messages: list[dict]) -> Iterator[str]:
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True
        )
        try:
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            response.close()


def make_llm(provider: str, model: str | None = None, base_url: str | None = None) -> LLM:
    if provider == "claude":
        from .claude import Claude

        return Claude(model)

    if provider == "custom":
        if not base_url or not model:
            raise SystemExit("--provider custom needs --base-url and --model")
        return OpenAICompatible(base_url, model, os.environ.get("LLM_API_KEY"))

    url, default_model, key_name = PRESETS[provider]
    api_key = os.environ.get(key_name)
    if not api_key:
        raise SystemExit(f"Set {key_name} to use {provider}")
    return OpenAICompatible(url, model or default_model, api_key)
