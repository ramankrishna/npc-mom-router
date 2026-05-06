import json

import httpx
import pytest
import respx

from npc_mom_router.router.npc_fast import NPCFastRouter

BASE = "http://localhost:8001/v1"
MESSAGES = [{"role": "user", "content": "What is 2+2?"}]


def _mock_response(route: str, reason: str) -> dict:
    return {
        "choices": [
            {"message": {"content": json.dumps({"route": route, "reason": reason})}}
        ]
    }


@respx.mock
def test_fast_route():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_mock_response("fast", "simple math"))
    )
    router = NPCFastRouter(base_url=BASE)
    decision = router.route(MESSAGES)
    assert decision.route == "fast"
    assert decision.reason == "simple math"


@respx.mock
def test_heavy_route():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_mock_response("heavy", "complex reasoning"))
    )
    router = NPCFastRouter(base_url=BASE)
    decision = router.route(MESSAGES)
    assert decision.route == "heavy"


@respx.mock
def test_failsafe_on_bad_json():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})
    )
    router = NPCFastRouter(base_url=BASE)
    decision = router.route(MESSAGES)
    assert decision.route == "heavy"
    assert decision.reason == "router_failsafe"


@respx.mock
def test_failsafe_on_http_error():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(500, text="server error")
    )
    router = NPCFastRouter(base_url=BASE)
    decision = router.route(MESSAGES)
    assert decision.route == "heavy"
    assert decision.reason == "router_failsafe"


@respx.mock
def test_failsafe_on_connection_error():
    respx.post(f"{BASE}/chat/completions").mock(side_effect=httpx.ConnectError("conn refused"))
    router = NPCFastRouter(base_url=BASE)
    decision = router.route(MESSAGES)
    assert decision.route == "heavy"


@respx.mock
@pytest.mark.asyncio
async def test_async_fast_route():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_mock_response("fast", "simple math"))
    )
    router = NPCFastRouter(base_url=BASE)
    decision = await router.async_route(MESSAGES)
    assert decision.route == "fast"


@respx.mock
@pytest.mark.asyncio
async def test_async_failsafe():
    respx.post(f"{BASE}/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    router = NPCFastRouter(base_url=BASE)
    decision = await router.async_route(MESSAGES)
    assert decision.route == "heavy"
