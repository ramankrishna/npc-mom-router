# npc-mom-router — pairwise quality eval

## Headline

- **88.5%** of fast-routed responses (177/200) rated acceptable by an independent judge.
- **16.5%** (33/200) cases where the heavy counterfactual was materially better.
- **83.0%** (166/200) net wins for routing — fast was acceptable AND heavy did not provide a materially better answer.

## Methodology

200 fast-routed prompts were sampled from the samples-20260508-0103.json sidecar produced by `benchmarks/cost_savings.py`, balanced across the nine `HuggingFaceH4/no_robots` categories proportional to each category's fast-routed count in the cost-savings run. For each prompt we generated a heavy counterfactual using `anthropic/claude-sonnet-4-5` (same `max_tokens=1024` as the cost-savings run), then submitted the original request plus both responses to `openai/gpt-5` for a pairwise verdict.

A/B order is randomized per sample so the judge does not know which response is fast vs heavy. The judge returns a pydantic-validated JSON object with five fields: `a_acceptable` (bool), `b_acceptable` (bool), `preferred` (a/b/tie), `margin` (none/minor/moderate/significant), and `reason` (one sentence). After parsing, the A/B verdict is mapped back to fast vs heavy. `heavy_materially_better` is computed as `heavy preferred AND margin >= moderate` — stylistic edges (margin=minor) are not counted as material wins for the heavy backend. On malformed JSON the judge is retried once with a stricter `OUTPUT JSON ONLY` preamble; only after a second failure is the sample logged as a failsafe. The judge runs with `reasoning_effort=minimal` since the rubric is simple.

## Limitations

- **Single judge.** Numbers reflect one model's verdicts. A different judge or human raters might rate differently.
- **No human spot-check.** The per-sample receipts file lets a reader audit individual verdicts, but no formal human re-rating was done.
- **Cross-vendor judging only partially mitigates judge bias.** GPT-5 evaluating Sonnet vs. Llama is less collusive than self-evaluation, but a judge can still share blind spots with one of the responses.
- **Coding tasks evaluated as text only.** No execution, no test-suite passes, no compiler checks. Judge is reasoning about code correctness from inspection.
- **Domain coverage = `no_robots` only.** Generalization to retrieval-heavy, tool-using, or domain-specific workloads is not measured here.

## Per-category breakdown

| Category | n | fast_acceptable_pct | heavy_better_pct |
|---|--:|--:|--:|
| Rewrite | 21 | 100.0% | 0.0% |
| Summarize | 26 | 100.0% | 11.5% |
| Classify | 25 | 96.0% | 4.0% |
| Closed QA | 25 | 96.0% | 8.0% |
| Coding | 21 | 90.5% | 14.3% |
| Chat | 24 | 87.5% | 12.5% |
| Generation | 14 | 85.7% | 21.4% |
| Brainstorm | 19 | 79.0% | 31.6% |
| Open QA | 25 | 60.0% | 48.0% |

## Spend

- Heavy counterfactual generation (anthropic/claude-sonnet-4-5): $0.8109
- Judge calls (openai/gpt-5): $0.3562
- **Total**: $1.1671

## Reproducibility

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...
export HYPERBOLIC_API_KEY=...
uv run python benchmarks/cost_savings.py        # produces samples-<TS>.json
uv run python benchmarks/quality_eval/run_eval.py  # uses latest samples-*.json by default
```

Receipts: see `benchmarks/quality_eval/per_sample-<TS>.json` for the full prompt, fast response, heavy response, A/B order, and judge verdict for every sample.
