"""Async MoM routing for high-throughput applications."""
import asyncio

from npc_mom_router import AsyncMoMClient, BackendConfig, ZeroShotRouter

router = ZeroShotRouter(
    base_url="https://api.groq.com/openai/v1",
    api_key="YOUR_GROQ_KEY",
    model="llama-3.1-8b-instant",
)

client = AsyncMoMClient(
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
            kind="openai",
            api_key="YOUR_OPENAI_KEY",
            model="gpt-4o",
            cost_per_1m_input=2.50,
            cost_per_1m_output=10.00,
        ),
    },
)

PROMPTS = [
    "What's 100 / 4?",
    "Explain the CAP theorem and its implications for distributed systems design.",
    "List the planets in the solar system.",
    "Write a 500-word essay on the philosophical implications of the Turing test.",
    "What year was Python created?",
]


async def main() -> None:
    tasks = [
        client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": p}],
        )
        for p in PROMPTS
    ]
    responses = await asyncio.gather(*tasks)

    for prompt, resp in zip(PROMPTS, responses):
        print(f"[{resp._mom.route.upper()}] {prompt[:50]}... → ${resp._mom.cost_usd:.6f}")

    s = client.ledger.summary()
    print(f"\nBatch complete — {s['fast_requests']} fast, {s['heavy_requests']} heavy")
    print(f"Total cost: ${s['total_cost_usd']:.6f}")
    print(f"Savings: ${s['savings_vs_always_heavy_usd']:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
