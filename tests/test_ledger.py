import json
import tempfile
from pathlib import Path

from npc_mom_router.ledger import CostLedger
from npc_mom_router.types import BackendConfig, RoutingDecision

FAST_CFG = BackendConfig(
    kind="oai_compat",
    model="llama-fast",
    cost_per_1m_input=0.10,
    cost_per_1m_output=0.20,
)
HEAVY_CFG = BackendConfig(
    kind="openai",
    model="gpt-4o",
    cost_per_1m_input=5.00,
    cost_per_1m_output=15.00,
)
FAST_DEC = RoutingDecision(route="fast", reason="simple")
HEAVY_DEC = RoutingDecision(route="heavy", reason="complex")


def test_record_and_summary_empty():
    ledger = CostLedger()
    s = ledger.summary()
    assert s["total_requests"] == 0
    assert s["total_cost_usd"] == 0.0
    assert s["savings_vs_always_heavy_usd"] == 0.0


def test_record_fast_entry():
    ledger = CostLedger()
    ledger.set_heavy_config(HEAVY_CFG)
    entry = ledger.record(FAST_DEC, "fast", FAST_CFG, input_tokens=1000, output_tokens=500)
    assert entry.route == "fast"
    expected_usd = 1000 * 0.10 / 1_000_000 + 500 * 0.20 / 1_000_000
    assert abs(entry.usd - expected_usd) < 1e-10


def test_record_heavy_entry():
    ledger = CostLedger()
    entry = ledger.record(HEAVY_DEC, "heavy", HEAVY_CFG, input_tokens=2000, output_tokens=1000)
    expected = 2000 * 5.0 / 1_000_000 + 1000 * 15.0 / 1_000_000
    assert abs(entry.usd - expected) < 1e-10


def test_summary_counts():
    ledger = CostLedger()
    ledger.set_heavy_config(HEAVY_CFG)
    ledger.record(FAST_DEC, "fast", FAST_CFG, 1000, 500)
    ledger.record(FAST_DEC, "fast", FAST_CFG, 1000, 500)
    ledger.record(HEAVY_DEC, "heavy", HEAVY_CFG, 2000, 1000)
    s = ledger.summary()
    assert s["total_requests"] == 3
    assert s["fast_requests"] == 2
    assert s["heavy_requests"] == 1


def test_savings_calculation():
    ledger = CostLedger()
    ledger.set_heavy_config(HEAVY_CFG)
    ledger.record(FAST_DEC, "fast", FAST_CFG, input_tokens=1_000_000, output_tokens=1_000_000)
    s = ledger.summary()
    fast_cost = 1.0 * 0.10 + 1.0 * 0.20
    heavy_cost = 1.0 * 5.00 + 1.0 * 15.00
    expected_savings = heavy_cost - fast_cost
    assert abs(s["savings_vs_always_heavy_usd"] - expected_savings) < 1e-6


def test_savings_no_heavy_config():
    ledger = CostLedger()
    ledger.record(FAST_DEC, "fast", FAST_CFG, 1000, 500)
    s = ledger.summary()
    assert s["savings_vs_always_heavy_usd"] == 0.0


def test_dump_json():
    ledger = CostLedger()
    ledger.record(FAST_DEC, "fast", FAST_CFG, 100, 50)
    ledger.record(HEAVY_DEC, "heavy", HEAVY_CFG, 200, 100)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = Path(f.name)
    ledger.dump(path)
    data = json.loads(path.read_text())
    assert len(data) == 2
    assert data[0]["route"] == "fast"
    assert data[1]["route"] == "heavy"
    path.unlink()


def test_entries_property():
    ledger = CostLedger()
    ledger.record(FAST_DEC, "fast", FAST_CFG, 100, 50)
    entries = ledger.entries
    assert len(entries) == 1
    assert entries[0].route == "fast"
