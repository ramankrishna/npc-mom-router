"""Detailed cost tracking and ledger dump."""
import json

from npc_mom_router import BackendConfig, MoMClient, ZeroShotRouter

router = ZeroShotRouter(
    base_url="https://api.groq.com/openai/v1",
    api_key="YOUR_GROQ_KEY",
    model="llama-3.1-8b-instant",
)

client = MoMClient(
    router=router,
    backends={
        "fast": BackendConfig(
            kind="groq",
            api_key="YOUR_GROQ_KEY",
            model="llama-3.3-70b-versatile",
            cost_per_1m_input=0.59,
            cost_per_1m_output=0.79,
        ),
        "heavy": BackendConfig(
            kind="anthropic",
            api_key="YOUR_ANTHROPIC_KEY",
            model="claude-sonnet-4-5",
            cost_per_1m_input=3.0,
            cost_per_1m_output=15.0,
        ),
    },
)

prompts = [
    "What is the speed of light?",
    "Analyze the economic impact of AI on labor markets over the next decade.",
    "Translate 'hello' to French.",
    "Design a distributed caching system that handles 1M requests per second.",
    "What's 15% of 80?",
]

for p in prompts:
    resp = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": p}],
    )
    print(f"[{resp._mom.route}] {p[:50]}")

# Print summary
s = client.ledger.summary()
print("\n=== Cost Summary ===")
print(json.dumps(s, indent=2))

# Dump full ledger
client.ledger.dump("ledger.json")
print("\nFull ledger written to ledger.json")
