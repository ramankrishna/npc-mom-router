from __future__ import annotations

import json
import re

from .types import RoutingDecision

_FAILSAFE = RoutingDecision(route="heavy", reason="router_failsafe")

_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_routing_response(text: str) -> RoutingDecision:
    """Parse a routing model response into a RoutingDecision, failsafe to heavy."""
    text = text.strip()
    candidates = [text] + _JSON_RE.findall(text)
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and "route" in data:
                return RoutingDecision.model_validate(data)
        except (json.JSONDecodeError, Exception):
            continue
    return _FAILSAFE
