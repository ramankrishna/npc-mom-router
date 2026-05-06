from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from .backends.anthropic import AnthropicBackend
from .backends.groq import GroqBackend
from .backends.oai_compat import OAICompatBackend
from .backends.openai import OpenAIBackend
from .backends.vllm import VLLMBackend
from .ledger import CostLedger
from .router.base import Router
from .types import BackendConfig, RouteResult


def _build_backend(name: str, config: BackendConfig) -> Any:
    if config.kind == "anthropic":
        return AnthropicBackend(config)
    if config.kind == "openai":
        return OpenAIBackend(config)
    if config.kind == "groq":
        return GroqBackend(config)
    if config.kind == "vllm":
        return VLLMBackend(config)
    return OAICompatBackend(config)


def _attach_mom(response: Any, decision: Any, cost_entry: Any) -> Any:
    mom = SimpleNamespace(
        route=decision.route,
        reason=decision.reason,
        cost_usd=cost_entry.usd,
    )
    try:
        response._mom = mom
    except AttributeError:
        response = SimpleNamespace(**vars(response), _mom=mom)
    return response


class _AsyncCompletions:
    def __init__(self, client: "AsyncMoMClient") -> None:
        self._client = client

    async def create(
        self,
        model: str = "auto",
        messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Any:
        messages = messages or []
        result = await self._client.route_and_complete(messages, **kwargs)
        return _attach_mom(result.response, result.decision, result.cost_entry)


class _AsyncChat:
    def __init__(self, client: "AsyncMoMClient") -> None:
        self.completions = _AsyncCompletions(client)


class AsyncMoMClient:
    """Async Mixture-of-Models client with OpenAI-compatible interface."""

    def __init__(
        self,
        router: Router,
        backends: dict[str, BackendConfig],
    ) -> None:
        self._router = router
        self._backend_configs = backends
        self._backends = {name: _build_backend(name, cfg) for name, cfg in backends.items()}
        self._ledger = CostLedger()
        if "heavy" in backends:
            self._ledger.set_heavy_config(backends["heavy"])
        self.chat = _AsyncChat(self)

    @property
    def ledger(self) -> CostLedger:
        return self._ledger

    async def route_and_complete(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> RouteResult:
        decision = await self._router.async_route(messages)
        backend_name = decision.route
        if backend_name not in self._backends:
            backend_name = "heavy" if "heavy" in self._backends else next(iter(self._backends))
        backend = self._backends[backend_name]
        config = self._backend_configs[backend_name]

        response = await backend.async_generate(messages, **kwargs)

        input_tokens = 0
        output_tokens = 0
        if hasattr(response, "usage") and response.usage is not None:
            input_tokens = getattr(response.usage, "prompt_tokens", 0) or 0
            output_tokens = getattr(response.usage, "completion_tokens", 0) or 0

        cost_entry = self._ledger.record(
            decision=decision,
            backend_name=backend_name,
            backend_config=config,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

        return RouteResult(
            decision=decision,
            backend=backend_name,
            response=response,
            cost_entry=cost_entry,
        )
