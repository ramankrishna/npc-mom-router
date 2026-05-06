import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from npc_mom_router.router.zero_shot import ZeroShotRouter

MESSAGES = [{"role": "user", "content": "Summarize War and Peace"}]


def _make_oai_response(route: str, reason: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = json.dumps({"route": route, "reason": reason})
    return resp


def _make_bad_response() -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = "garbage text no json here"
    return resp


@patch("npc_mom_router.router.zero_shot.openai.OpenAI")
def test_heavy_route(MockOpenAI):
    instance = MockOpenAI.return_value
    instance.chat.completions.create.return_value = _make_oai_response("heavy", "long form")
    router = ZeroShotRouter(base_url="http://fake/v1", api_key="key", model="gpt-test")
    decision = router.route(MESSAGES)
    assert decision.route == "heavy"
    assert decision.reason == "long form"


@patch("npc_mom_router.router.zero_shot.openai.OpenAI")
def test_fast_route(MockOpenAI):
    instance = MockOpenAI.return_value
    instance.chat.completions.create.return_value = _make_oai_response("fast", "simple lookup")
    router = ZeroShotRouter(base_url="http://fake/v1", api_key="key", model="gpt-test")
    decision = router.route(MESSAGES)
    assert decision.route == "fast"


@patch("npc_mom_router.router.zero_shot.openai.OpenAI")
def test_failsafe_bad_json(MockOpenAI):
    instance = MockOpenAI.return_value
    instance.chat.completions.create.return_value = _make_bad_response()
    router = ZeroShotRouter(base_url="http://fake/v1", api_key="key", model="gpt-test")
    decision = router.route(MESSAGES)
    assert decision.route == "heavy"
    assert decision.reason == "router_failsafe"


@patch("npc_mom_router.router.zero_shot.openai.OpenAI")
def test_failsafe_on_exception(MockOpenAI):
    instance = MockOpenAI.return_value
    instance.chat.completions.create.side_effect = Exception("network error")
    router = ZeroShotRouter(base_url="http://fake/v1", api_key="key", model="gpt-test")
    decision = router.route(MESSAGES)
    assert decision.route == "heavy"
    assert decision.reason == "router_failsafe"


@patch("npc_mom_router.router.zero_shot.openai.AsyncOpenAI")
@patch("npc_mom_router.router.zero_shot.openai.OpenAI")
@pytest.mark.asyncio
async def test_async_heavy_route(MockOpenAI, MockAsyncOpenAI):
    async_instance = MockAsyncOpenAI.return_value
    async_instance.chat.completions.create = AsyncMock(
        return_value=_make_oai_response("heavy", "complex")
    )
    router = ZeroShotRouter(base_url="http://fake/v1", api_key="key", model="gpt-test")
    decision = await router.async_route(MESSAGES)
    assert decision.route == "heavy"


@patch("npc_mom_router.router.zero_shot.openai.AsyncOpenAI")
@patch("npc_mom_router.router.zero_shot.openai.OpenAI")
@pytest.mark.asyncio
async def test_async_failsafe(MockOpenAI, MockAsyncOpenAI):
    async_instance = MockAsyncOpenAI.return_value
    async_instance.chat.completions.create = AsyncMock(side_effect=Exception("timeout"))
    router = ZeroShotRouter(base_url="http://fake/v1", api_key="key", model="gpt-test")
    decision = await router.async_route(MESSAGES)
    assert decision.route == "heavy"
