from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class BackendConfig(BaseModel):
    kind: Literal["oai_compat", "openai", "anthropic", "groq", "vllm"]
    base_url: str | None = None
    api_key: str = ""
    model: str
    cost_per_1m_input: float = 0.0
    cost_per_1m_output: float = 0.0


class RoutingDecision(BaseModel):
    route: Literal["fast", "heavy"]
    reason: str


class CostEntry(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    route: Literal["fast", "heavy"]
    backend: str
    input_tokens: int
    output_tokens: int
    usd: float


class RouteResult(BaseModel):
    decision: RoutingDecision
    backend: str
    response: Any
    cost_entry: CostEntry

    model_config = {"arbitrary_types_allowed": True}
