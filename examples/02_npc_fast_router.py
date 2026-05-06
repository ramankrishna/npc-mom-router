"""MoM routing with a local vLLM NPC Fast model as the router."""
from npc_mom_router import BackendConfig, MoMClient, NPCFastRouter

# Requires a vLLM server running npc-fast-1.7b on port 8001
router = NPCFastRouter(
    base_url="http://localhost:8001/v1",
    model="npc-fast-1.7b",
)

client = MoMClient(
    router=router,
    backends={
        "fast": BackendConfig(
            kind="vllm",
            base_url="http://localhost:8000/v1",
            api_key="placeholder",
            model="Qwen/Qwen2.5-7B-Instruct",
            cost_per_1m_input=0.05,
            cost_per_1m_output=0.10,
        ),
        "heavy": BackendConfig(
            kind="openai",
            api_key="YOUR_OPENAI_KEY",
            model="gpt-4o",
            cost_per_1m_input=2.50,
            cost_per_1m_output=10.00,
        ),
    },
)

questions = [
    "What is 42 * 17?",
    "Write a detailed technical comparison of transformer attention mechanisms vs state-space models.",
    "Convert this CSV to JSON: name,age\nAlice,30\nBob,25",
]

for q in questions:
    resp = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": q}],
    )
    print(f"\nQ: {q[:60]}...")
    print(f"Route: {resp._mom.route} | Reason: {resp._mom.reason}")
    print(f"Cost: ${resp._mom.cost_usd:.6f}")

print("\n--- Session Summary ---")
s = client.ledger.summary()
print(f"Total requests: {s['total_requests']}")
print(f"Fast: {s['fast_requests']} | Heavy: {s['heavy_requests']}")
print(f"Total cost: ${s['total_cost_usd']:.6f}")
print(f"Savings vs always-heavy: ${s['savings_vs_always_heavy_usd']:.6f}")
