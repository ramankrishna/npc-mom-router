"""Access the full RouteResult for detailed per-request metadata."""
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
            kind="oai_compat",
            base_url="https://api.groq.com/openai/v1",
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

messages = [{"role": "user", "content": "Explain gradient descent in one paragraph."}]
result = client.route_and_complete(messages)

print(f"Route decision: {result.decision.route}")
print(f"Reason: {result.decision.reason}")
print(f"Backend used: {result.backend}")
print(f"Input tokens: {result.cost_entry.input_tokens}")
print(f"Output tokens: {result.cost_entry.output_tokens}")
print(f"Cost (USD): ${result.cost_entry.usd:.6f}")
print(f"\nAnswer: {result.response.choices[0].message.content}")
