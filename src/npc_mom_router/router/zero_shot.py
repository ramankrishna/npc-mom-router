from __future__ import annotations

from typing import Any

import openai

from ..schema import parse_routing_response
from ..types import RoutingDecision
from .prompts import ROUTING_SYSTEM_PROMPT


class ZeroShotRouter:
    """Routes by prompting any OpenAI-compatible model."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 15.0,
    ) -> None:
        self._model = model
        self._timeout = timeout
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )
        self._async_client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )

    def _build_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, str]]:
        user_content = " ".join(
            m["content"] for m in messages if m.get("role") == "user" and m.get("content")
        )
        return [
            {"role": "system", "content": ROUTING_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        try:
            routing_messages = self._build_messages(messages)
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=routing_messages,
                max_tokens=64,
                temperature=0.0,
            )
            text = resp.choices[0].message.content or ""
            return parse_routing_response(text)
        except Exception:
            return RoutingDecision(route="heavy", reason="router_failsafe")

    async def async_route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        try:
            routing_messages = self._build_messages(messages)
            resp = await self._async_client.chat.completions.create(
                model=self._model,
                messages=routing_messages,
                max_tokens=64,
                temperature=0.0,
            )
            text = resp.choices[0].message.content or ""
            return parse_routing_response(text)
        except Exception:
            return RoutingDecision(route="heavy", reason="router_failsafe")
