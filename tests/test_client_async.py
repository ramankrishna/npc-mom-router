from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from npc_mom_router import AsyncMoMClient, BackendConfig
from npc_mom_router.types import RoutingDecision

FAST_CFG = BackendConfig(
    kind="oai_compat",
    base_url="http://fast-llm/v1",
    api_key="key",
    model="fast-model",
    cost_per_1m_input=0.10,
    cost_per_1m_output=0.20,
)
HEAVY_CFG = BackendConfig(
    kind="oai_compat",
    base_url="http://heavy-llm/v1",
    api_key="key",
    model="heavy-model",
    cost_per_1m_input=5.00,
    cost_per_1m_output=15.00,
)
MESSAGES = [{"role": "user", "content": "What is the capital of France?"}]


def _make_oai_response(content: str = "Paris") -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.usage.prompt_tokens = 8
    resp.usage.completion_tokens = 3
    return resp


def _make_async_router(route: str) -> MagicMock:
    router = MagicMock()
    router.async_route = AsyncMock(return_value=RoutingDecision(route=route, reason="async_test"))
    return router


@patch("npc_mom_router.async_client.OAICompatBackend")
@pytest.mark.asyncio
async def test_async_fast_route(MockBackend):
    instance = MockBackend.return_value
    instance.async_generate = AsyncMock(return_value=_make_oai_response("4"))

    router = _make_async_router("fast")
    client = AsyncMoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    result = await client.route_and_complete(MESSAGES)

    assert result.decision.route == "fast"
    assert result.backend == "fast"


@patch("npc_mom_router.async_client.OAICompatBackend")
@pytest.mark.asyncio
async def test_async_heavy_route(MockBackend):
    instance = MockBackend.return_value
    instance.async_generate = AsyncMock(return_value=_make_oai_response("deep"))

    router = _make_async_router("heavy")
    client = AsyncMoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    result = await client.route_and_complete(MESSAGES)

    assert result.decision.route == "heavy"
    assert result.backend == "heavy"


@patch("npc_mom_router.async_client.OAICompatBackend")
@pytest.mark.asyncio
async def test_async_chat_completions_interface(MockBackend):
    instance = MockBackend.return_value
    instance.async_generate = AsyncMock(return_value=_make_oai_response("Paris"))

    router = _make_async_router("fast")
    client = AsyncMoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    resp = await client.chat.completions.create(model="auto", messages=MESSAGES)

    assert resp._mom.route == "fast"
    assert resp._mom.reason == "async_test"
    assert isinstance(resp._mom.cost_usd, float)


@patch("npc_mom_router.async_client.OAICompatBackend")
@pytest.mark.asyncio
async def test_async_ledger_records(MockBackend):
    instance = MockBackend.return_value
    instance.async_generate = AsyncMock(return_value=_make_oai_response("ok"))

    router = _make_async_router("fast")
    client = AsyncMoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    await client.route_and_complete(MESSAGES)
    await client.route_and_complete(MESSAGES)

    s = client.ledger.summary()
    assert s["total_requests"] == 2
    assert s["fast_requests"] == 2


@patch("npc_mom_router.async_client.OAICompatBackend")
@pytest.mark.asyncio
async def test_async_unknown_route_falls_back(MockBackend):
    instance = MockBackend.return_value
    instance.async_generate = AsyncMock(return_value=_make_oai_response("ok"))

    router = MagicMock()
    router.async_route = AsyncMock(return_value=RoutingDecision(route="fast", reason="test"))

    client = AsyncMoMClient(router=router, backends={"heavy": HEAVY_CFG})
    result = await client.route_and_complete(MESSAGES)
    assert result.backend == "heavy"
