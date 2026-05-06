from unittest.mock import MagicMock, patch

import openai
import pytest

from npc_mom_router.backends.oai_compat import OAICompatBackend
from npc_mom_router.exceptions import BackendError
from npc_mom_router.types import BackendConfig

CONFIG = BackendConfig(
    kind="oai_compat",
    base_url="http://fake-llm/v1",
    api_key="test-key",
    model="fake-model",
    cost_per_1m_input=0.5,
    cost_per_1m_output=1.0,
)

MESSAGES = [{"role": "user", "content": "Hello"}]


def _make_oai_response(content: str = "Hi there") -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    return resp


@patch("npc_mom_router.backends.oai_compat.openai.OpenAI")
def test_generate_returns_response(MockOpenAI):
    instance = MockOpenAI.return_value
    instance.chat.completions.create.return_value = _make_oai_response("Hello back")
    backend = OAICompatBackend(CONFIG)
    resp = backend.generate(MESSAGES)
    assert resp.choices[0].message.content == "Hello back"


@patch("npc_mom_router.backends.oai_compat.openai.OpenAI")
def test_generate_raises_backend_error(MockOpenAI):
    instance = MockOpenAI.return_value
    instance.chat.completions.create.side_effect = openai.APIConnectionError(request=MagicMock())
    backend = OAICompatBackend(CONFIG)
    with pytest.raises(BackendError):
        backend.generate(MESSAGES)


@patch("npc_mom_router.backends.oai_compat.openai.AsyncOpenAI")
@patch("npc_mom_router.backends.oai_compat.openai.OpenAI")
@pytest.mark.asyncio
async def test_async_generate(MockOpenAI, MockAsyncOpenAI):
    from unittest.mock import AsyncMock
    async_instance = MockAsyncOpenAI.return_value
    async_instance.chat.completions.create = AsyncMock(return_value=_make_oai_response("Async hi"))
    backend = OAICompatBackend(CONFIG)
    resp = await backend.async_generate(MESSAGES)
    assert resp.choices[0].message.content == "Async hi"


@patch("npc_mom_router.backends.oai_compat.openai.AsyncOpenAI")
@patch("npc_mom_router.backends.oai_compat.openai.OpenAI")
@pytest.mark.asyncio
async def test_async_generate_raises_backend_error(MockOpenAI, MockAsyncOpenAI):
    from unittest.mock import AsyncMock
    async_instance = MockAsyncOpenAI.return_value
    async_instance.chat.completions.create = AsyncMock(
        side_effect=openai.APIConnectionError(request=MagicMock())
    )
    backend = OAICompatBackend(CONFIG)
    with pytest.raises(BackendError):
        await backend.async_generate(MESSAGES)
