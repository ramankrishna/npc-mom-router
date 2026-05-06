from __future__ import annotations

from typing import Any

from ..types import BackendConfig
from .oai_compat import OAICompatBackend


class OpenAIBackend(OAICompatBackend):
    """OpenAI backend (api.openai.com)."""

    def __init__(self, config: BackendConfig) -> None:
        resolved = config.model_copy(
            update={"base_url": config.base_url or "https://api.openai.com/v1"}
        )
        super().__init__(resolved)

    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return super().generate(messages, **kwargs)

    async def async_generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return await super().async_generate(messages, **kwargs)
