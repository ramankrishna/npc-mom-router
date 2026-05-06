from __future__ import annotations

from typing import Any

from ..types import BackendConfig
from .oai_compat import OAICompatBackend

_GROQ_BASE = "https://api.groq.com/openai/v1"


class GroqBackend(OAICompatBackend):
    """Groq backend via OpenAI-compatible API."""

    def __init__(self, config: BackendConfig) -> None:
        resolved = config.model_copy(update={"base_url": config.base_url or _GROQ_BASE})
        super().__init__(resolved)

    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return super().generate(messages, **kwargs)

    async def async_generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return await super().async_generate(messages, **kwargs)
