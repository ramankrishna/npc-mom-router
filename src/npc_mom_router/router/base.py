from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..types import RoutingDecision


@runtime_checkable
class Router(Protocol):
    def route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        ...

    async def async_route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        ...
