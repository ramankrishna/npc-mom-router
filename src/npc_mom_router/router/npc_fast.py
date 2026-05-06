from __future__ import annotations

from typing import Any

import httpx

from ..schema import parse_routing_response
from ..types import RoutingDecision
from .prompts import ROUTING_SYSTEM_PROMPT


class NPCFastRouter:
    """Routes via a local vLLM endpoint running the NPC Fast model."""

    def __init__(
        self,
        base_url: str = "http://localhost:8001/v1",
        model: str = "npc-fast-1.7b",
        timeout: float = 10.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout

    def _build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        user_content = " ".join(
            m["content"] for m in messages if m.get("role") == "user" and m.get("content")
        )
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": ROUTING_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
        }

    def route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        payload = self._build_payload(messages)
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(f"{self._base_url}/chat/completions", json=payload)
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                return parse_routing_response(text)
        except Exception:
            return RoutingDecision(route="heavy", reason="router_failsafe")

    async def async_route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        payload = self._build_payload(messages)
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(f"{self._base_url}/chat/completions", json=payload)
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                return parse_routing_response(text)
        except Exception:
            return RoutingDecision(route="heavy", reason="router_failsafe")
