from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .types import BackendConfig, CostEntry, RoutingDecision


class CostLedger:
    def __init__(self) -> None:
        self._entries: list[CostEntry] = []
        self._heavy_config: BackendConfig | None = None

    def set_heavy_config(self, config: BackendConfig) -> None:
        self._heavy_config = config

    def record(
        self,
        decision: RoutingDecision,
        backend_name: str,
        backend_config: BackendConfig,
        input_tokens: int,
        output_tokens: int,
    ) -> CostEntry:
        usd = (
            input_tokens * backend_config.cost_per_1m_input / 1_000_000
            + output_tokens * backend_config.cost_per_1m_output / 1_000_000
        )
        entry = CostEntry(
            route=decision.route,
            backend=backend_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usd=usd,
        )
        self._entries.append(entry)
        return entry

    def summary(self) -> dict[str, Any]:
        total = len(self._entries)
        fast = [e for e in self._entries if e.route == "fast"]
        heavy = [e for e in self._entries if e.route == "heavy"]
        total_cost = sum(e.usd for e in self._entries)

        savings = 0.0
        if self._heavy_config is not None:
            for e in fast:
                heavy_cost = (
                    e.input_tokens * self._heavy_config.cost_per_1m_input / 1_000_000
                    + e.output_tokens * self._heavy_config.cost_per_1m_output / 1_000_000
                )
                savings += heavy_cost - e.usd

        return {
            "total_requests": total,
            "fast_requests": len(fast),
            "heavy_requests": len(heavy),
            "total_cost_usd": round(total_cost, 8),
            "savings_vs_always_heavy_usd": round(savings, 8),
        }

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                [e.model_dump(mode="json") for e in self._entries],
                indent=2,
                default=str,
            )
        )

    @property
    def entries(self) -> list[CostEntry]:
        return list(self._entries)
