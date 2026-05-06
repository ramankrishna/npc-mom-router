from __future__ import annotations

from typing import Any

import openai

from ..exceptions import BackendError
from ..types import BackendConfig


class OAICompatBackend:
    """Generic backend for any OpenAI-compatible API."""

    def __init__(self, config: BackendConfig) -> None:
        self._config = config
        kwargs: dict[str, Any] = {"api_key": config.api_key or "placeholder"}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        self._client = openai.OpenAI(**kwargs)
        self._async_client = openai.AsyncOpenAI(**kwargs)

    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        try:
            return self._client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                **kwargs,
            )
        except openai.OpenAIError as exc:
            raise BackendError(str(exc)) from exc

    async def async_generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        try:
            return await self._async_client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                **kwargs,
            )
        except openai.OpenAIError as exc:
            raise BackendError(str(exc)) from exc
