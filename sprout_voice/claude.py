from typing import Iterator

import anthropic

DEFAULT_MODEL = "claude-sonnet-5-5"

SHORT_NAMES = {
    "sonnet": "claude-sonnet-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
    "claude-opus": "claude-opus-5-5",
    "haiku": "claude-haiku-5-5",
    "claude-haiku": "claude-haiku-5-5",
}


class Claude:
    def __init__(self, model: str | None = None, effort: str = "low"):
        self.client = anthropic.Anthropic()
        self.model = SHORT_NAMES.get(model, model or DEFAULT_MODEL)
        self.effort = effort

    def stream(self, messages: list[dict]) -> Iterator[str]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        conversation = [m for m in messages if m["role"] != "system"]
        said_anything = False

        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=64000,
            system=system,
            messages=conversation,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            for text in stream.text_stream:
                said_anything = True
                yield text
            final = stream.get_final_message()

        if final.stop_reason == "refusal" and not said_anything:
            yield "Sorry, I can't help with that one."
