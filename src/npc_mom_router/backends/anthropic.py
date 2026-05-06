from __future__ import annotations

from typing import Any

import anthropic as anthropic_sdk

from ..exceptions import BackendError
from ..types import BackendConfig


def _to_oai_response(message: anthropic_sdk.types.Message, model: str) -> Any:
    """Wrap an Anthropic Message in an OpenAI-shaped object for uniform handling."""
    from types import SimpleNamespace

    content = message.content[0].text if message.content else ""
    return SimpleNamespace(
        id=message.id,
        model=model,
        choices=[
            SimpleNamespace(
                index=0,
                message=SimpleNamespace(role="assistant", content=content),
                finish_reason=message.stop_reason or "stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=message.usage.input_tokens,
            completion_tokens=message.usage.output_tokens,
            total_tokens=message.usage.input_tokens + message.usage.output_tokens,
        ),
    )


class AnthropicBackend:
    """Anthropic backend using the native Anthropic SDK."""

    def __init__(self, config: BackendConfig) -> None:
        self._config = config
        self._client = anthropic_sdk.Anthropic(api_key=config.api_key)
        self._async_client = anthropic_sdk.AsyncAnthropic(api_key=config.api_key)

    def _split_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, str]]]:
        system = ""
        chat: list[dict[str, str]] = []
        for m in messages:
            if m.get("role") == "system":
                system = m.get("content", "")
            else:
                chat.append({"role": m["role"], "content": m.get("content", "")})
        return system, chat

    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        system, chat = self._split_messages(messages)
        try:
            create_kwargs: dict[str, Any] = {
                "model": self._config.model,
                "max_tokens": kwargs.pop("max_tokens", 4096),
                "messages": chat,
                **kwargs,
            }
            if system:
                create_kwargs["system"] = system
            msg = self._client.messages.create(**create_kwargs)
            return _to_oai_response(msg, self._config.model)
        except anthropic_sdk.APIError as exc:
            raise BackendError(str(exc)) from exc

    async def async_generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        system, chat = self._split_messages(messages)
        try:
            create_kwargs: dict[str, Any] = {
                "model": self._config.model,
                "max_tokens": kwargs.pop("max_tokens", 4096),
                "messages": chat,
                **kwargs,
            }
            if system:
                create_kwargs["system"] = system
            msg = await self._async_client.messages.create(**create_kwargs)
            return _to_oai_response(msg, self._config.model)
        except anthropic_sdk.APIError as exc:
            raise BackendError(str(exc)) from exc
