from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Backend(Protocol):
    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        ...

    async def async_generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        ...
