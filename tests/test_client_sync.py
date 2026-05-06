from unittest.mock import MagicMock, patch

from npc_mom_router import BackendConfig, MoMClient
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
MESSAGES = [{"role": "user", "content": "What is 2+2?"}]


def _make_oai_response(content: str = "4") -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    return resp


def _make_router(route: str) -> MagicMock:
    router = MagicMock()
    router.route.return_value = RoutingDecision(route=route, reason="test")
    return router


@patch("npc_mom_router.client.OAICompatBackend")
def test_fast_route_used(MockBackend):
    instance = MockBackend.return_value
    instance.generate.return_value = _make_oai_response("4")

    router = _make_router("fast")
    client = MoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    result = client.route_and_complete(MESSAGES)

    assert result.decision.route == "fast"
    assert result.backend == "fast"
    router.route.assert_called_once_with(MESSAGES)


@patch("npc_mom_router.client.OAICompatBackend")
def test_heavy_route_used(MockBackend):
    instance = MockBackend.return_value
    instance.generate.return_value = _make_oai_response("deep answer")

    router = _make_router("heavy")
    client = MoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    result = client.route_and_complete(MESSAGES)

    assert result.decision.route == "heavy"
    assert result.backend == "heavy"


@patch("npc_mom_router.client.OAICompatBackend")
def test_chat_completions_interface(MockBackend):
    instance = MockBackend.return_value
    instance.generate.return_value = _make_oai_response("Paris")

    router = _make_router("fast")
    client = MoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    resp = client.chat.completions.create(model="auto", messages=MESSAGES)

    assert resp._mom.route == "fast"
    assert resp._mom.reason == "test"
    assert isinstance(resp._mom.cost_usd, float)


@patch("npc_mom_router.client.OAICompatBackend")
def test_ledger_records_entry(MockBackend):
    instance = MockBackend.return_value
    instance.generate.return_value = _make_oai_response("ok")

    router = _make_router("fast")
    client = MoMClient(router=router, backends={"fast": FAST_CFG, "heavy": HEAVY_CFG})
    client.route_and_complete(MESSAGES)
    client.route_and_complete(MESSAGES)

    s = client.ledger.summary()
    assert s["total_requests"] == 2
    assert s["fast_requests"] == 2


@patch("npc_mom_router.client.OAICompatBackend")
def test_unknown_route_falls_back_to_heavy(MockBackend):
    instance = MockBackend.return_value
    instance.generate.return_value = _make_oai_response("ok")

    router = MagicMock()
    router.route.return_value = RoutingDecision(route="fast", reason="test")

    client = MoMClient(router=router, backends={"heavy": HEAVY_CFG})
    result = client.route_and_complete(MESSAGES)
    assert result.backend == "heavy"
