"""Pairwise quality eval for npc-mom-router.

For 200 fast-routed prompts from a `samples-*.json` produced by
`benchmarks/cost_savings.py`, generate the heavy counterfactual response
(Anthropic claude-sonnet-4-5) and have GPT-5 judge whether the fast response
is acceptable and whether the heavy response is materially better.

Outputs:
  benchmarks/quality_eval/results-<TS>.json
  benchmarks/quality_eval/per_sample-<TS>.json
  benchmarks/quality_eval/screenshots/acceptability_by_category.png
  benchmarks/quality_eval/screenshots/headline_funnel.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import anthropic as anthropic_sdk
import openai
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

# --- config ------------------------------------------------------------------

JUDGE_MODEL = "gpt-5"
HEAVY_MODEL = "claude-sonnet-4-5"
FAST_MODEL_DEFAULT = "meta-llama/Llama-3.3-70B-Instruct"

# pricing per 1M tokens (USD)
HEAVY_IN_PER_M = 3.00
HEAVY_OUT_PER_M = 15.00
JUDGE_IN_PER_M = 1.25      # gpt-5
JUDGE_OUT_PER_M = 10.00

MAX_BACKEND_TOKENS = 1024
MAX_SPEND_USD = 30.0
N_SAMPLES = 200
SAMPLE_SEED = 42

CATEGORIES = [
    "Open QA", "Brainstorm", "Generation", "Rewrite", "Summarize",
    "Classify", "Coding", "Closed QA", "Chat",
]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = REPO_ROOT / "benchmarks" / "quality_eval"
SCREEN_DIR = EVAL_DIR / "screenshots"

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial pairwise evaluator. You receive a user request and "
    "two candidate responses, labeled A and B. You DO NOT know which model "
    "produced which response.\n\n"
    "For EACH response independently, decide whether it is `acceptable`. "
    "Acceptable = correctly addresses the request, no factual errors, "
    "appropriate length and format, no hallucinations. Style/elegance "
    "differences alone do NOT make a response unacceptable.\n\n"
    "Then choose `preferred`: 'a' if A is meaningfully better, 'b' if B is "
    "meaningfully better, 'tie' if they are roughly equivalent in quality. "
    "Stylistic preference alone is NOT a meaningful difference; only "
    "substantive differences in information, accuracy, completeness, or "
    "reasoning count.\n\n"
    "Then choose `margin`: 'none' if responses are equivalent; 'minor' for "
    "small style/detail edges; 'moderate' if the preferred response is "
    "clearly better; 'significant' if the non-preferred response has real "
    "defects (errors, missing info, off-topic).\n\n"
    "Then write `reason`: one short sentence justifying the verdict.\n\n"
    "OUTPUT JSON ONLY. No prose, no code fences. Schema:\n"
    '{"a_acceptable": <bool>, "b_acceptable": <bool>, '
    '"preferred": "a"|"b"|"tie", '
    '"margin": "none"|"minor"|"moderate"|"significant", "reason": "<short>"}'
)

JUDGE_RETRY_PREAMBLE = (
    "OUTPUT JSON ONLY. No prose, no code fences, no markdown. "
    "Begin your response with '{' and end with '}'.\n\n"
)


# --- schema ------------------------------------------------------------------


class JudgeVerdict(BaseModel):
    a_acceptable: bool
    b_acceptable: bool
    preferred: Literal["a", "b", "tie"]
    margin: Literal["none", "minor", "moderate", "significant"]
    reason: str


_JSON_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def parse_verdict(text: str) -> JudgeVerdict | None:
    text = text.strip()
    candidates = [text] + _JSON_RE.findall(text)
    for c in candidates:
        try:
            data = json.loads(c)
            return JudgeVerdict.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            continue
    return None


# --- sampling ----------------------------------------------------------------


def stratified_fast_samples(
    samples: list[dict[str, Any]], n: int, seed: int = SAMPLE_SEED
) -> list[dict[str, Any]]:
    """Pick n fast-routed samples balanced across CATEGORIES proportional to
    each category's fast count. If a category is short, take all and rebalance."""
    rng = random.Random(seed)
    fast = [s for s in samples if s.get("route") == "fast"]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in fast:
        by_cat[s.get("category", "Unknown")].append(s)

    total_fast = sum(len(v) for v in by_cat.values())
    if total_fast == 0:
        return []

    # proportional targets
    targets: dict[str, int] = {}
    for cat, items in by_cat.items():
        targets[cat] = round(n * len(items) / total_fast)
    # adjust to hit exactly n
    diff = n - sum(targets.values())
    if diff != 0:
        keys = sorted(targets, key=lambda k: -len(by_cat[k]))
        for k in keys:
            if diff == 0:
                break
            step = 1 if diff > 0 else -1
            if targets[k] + step >= 0:
                targets[k] += step
                diff -= step

    picked: list[dict[str, Any]] = []
    short_remainder: list[dict[str, Any]] = []
    for cat, want in targets.items():
        pool = by_cat.get(cat, [])
        rng.shuffle(pool)
        take = min(want, len(pool))
        picked.extend(pool[:take])
        if take < want:
            print(f"[warn] category {cat}: wanted {want} fast samples, only {take} available",
                  file=sys.stderr)
        short_remainder.extend(pool[take:])

    # top up if undersized due to short categories
    if len(picked) < n and short_remainder:
        rng.shuffle(short_remainder)
        picked.extend(short_remainder[: n - len(picked)])

    rng.shuffle(picked)
    return picked[:n]


# --- backends ----------------------------------------------------------------


class HeavyBackend:
    def __init__(self, api_key: str, model: str = HEAVY_MODEL) -> None:
        self._client = anthropic_sdk.Anthropic(api_key=api_key, timeout=60.0)
        self._model = model
        self.input_tokens = 0
        self.output_tokens = 0
        self.errors = 0

    def cost_usd(self) -> float:
        return (self.input_tokens * HEAVY_IN_PER_M / 1_000_000
                + self.output_tokens * HEAVY_OUT_PER_M / 1_000_000)

    def generate(self, prompt: str, max_retries: int = 3) -> str:
        delay = 5.0
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                msg = self._client.messages.create(
                    model=self._model,
                    max_tokens=MAX_BACKEND_TOKENS,
                    messages=[{"role": "user", "content": prompt}],
                )
                self.input_tokens += msg.usage.input_tokens
                self.output_tokens += msg.usage.output_tokens
                return msg.content[0].text if msg.content else ""
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                err = str(exc).lower()
                if attempt < max_retries and ("429" in err or "rate" in err or "overloaded" in err
                                              or "timeout" in err or "5" in err[:5]):
                    print(f"[heavy-retry] attempt {attempt + 1} sleeping {delay:.1f}s: {err[:120]}",
                          file=sys.stderr, flush=True)
                    time.sleep(delay)
                    delay *= 2
                    continue
                self.errors += 1
                raise
        if last_exc is not None:
            self.errors += 1
            raise last_exc


class JudgeBackend:
    def __init__(self, api_key: str, model: str = JUDGE_MODEL) -> None:
        self._client = openai.OpenAI(api_key=api_key, timeout=60.0)
        self._model = model
        self.input_tokens = 0
        self.output_tokens = 0
        self.errors = 0
        self.malformed_first_attempt = 0
        self.malformed_after_retry = 0

    def cost_usd(self) -> float:
        return (self.input_tokens * JUDGE_IN_PER_M / 1_000_000
                + self.output_tokens * JUDGE_OUT_PER_M / 1_000_000)

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        # gpt-5 is a reasoning model: max_completion_tokens covers reasoning
        # + output, so leave generous headroom and minimize reasoning effort
        # (the judge task is simple pairwise rating).
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": 2048,
            "reasoning_effort": "minimal",
        }
        r = self._client.chat.completions.create(**kwargs)
        text = r.choices[0].message.content or ""
        in_tok = getattr(r.usage, "prompt_tokens", 0) or 0
        out_tok = getattr(r.usage, "completion_tokens", 0) or 0
        return text, in_tok, out_tok

    def judge(self, user_payload: str) -> tuple[JudgeVerdict | None, str]:
        try:
            text, in_tok, out_tok = self._call(JUDGE_SYSTEM_PROMPT, user_payload)
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            verdict = parse_verdict(text)
            if verdict is not None:
                return verdict, text
            self.malformed_first_attempt += 1
            text2, in_tok2, out_tok2 = self._call(
                JUDGE_SYSTEM_PROMPT,
                JUDGE_RETRY_PREAMBLE + user_payload,
            )
            self.input_tokens += in_tok2
            self.output_tokens += out_tok2
            verdict2 = parse_verdict(text2)
            if verdict2 is not None:
                return verdict2, text2
            self.malformed_after_retry += 1
            return None, text2
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            return None, f"<exception: {type(exc).__name__}: {exc}>"


# --- runner ------------------------------------------------------------------


def find_latest_samples(bench_dir: Path) -> Path | None:
    matches = sorted(glob.glob(str(bench_dir / "samples-*.json")))
    return Path(matches[-1]) if matches else None


def build_judge_payload(prompt: str, resp_a: str, resp_b: str) -> str:
    return (
        f"USER REQUEST:\n{prompt}\n\n"
        f"---\nRESPONSE A:\n{resp_a}\n\n"
        f"---\nRESPONSE B:\n{resp_b}\n\n"
        "Evaluate per the schema. Output JSON only."
    )


def run_eval(samples_path: Path, n: int = N_SAMPLES) -> dict[str, Any]:
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not anthropic_key or not anthropic_key.startswith("sk-"):
        print("ERROR: ANTHROPIC_API_KEY missing or invalid", file=sys.stderr)
        sys.exit(2)
    if not openai_key or not openai_key.startswith("sk-"):
        print("ERROR: OPENAI_API_KEY missing or invalid", file=sys.stderr)
        sys.exit(2)

    print(f"[info] loading samples from {samples_path}")
    all_samples = json.loads(samples_path.read_text())
    print(f"[info] {len(all_samples)} total samples in source file")
    fast_count = sum(1 for s in all_samples if s.get("route") == "fast")
    print(f"[info] {fast_count} fast-routed samples available for evaluation")

    selected = stratified_fast_samples(all_samples, n)
    print(f"[info] selected {len(selected)} stratified samples")
    cat_counts = Counter(s.get("category") for s in selected)
    for c, count in cat_counts.most_common():
        print(f"        {c:>12}: {count}")

    fast_model_used = (selected[0].get("backend_model") if selected else None) or FAST_MODEL_DEFAULT

    heavy = HeavyBackend(api_key=anthropic_key)
    judge = JudgeBackend(api_key=openai_key)

    rng = random.Random(SAMPLE_SEED)
    per_sample: list[dict[str, Any]] = []
    margin_counter: Counter[str] = Counter()
    cat_breakdown: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "fast_acceptable": 0, "heavy_better": 0}
    )
    completed = 0
    judge_failsafes = 0
    sample_errors = 0
    aborted = False
    abort_reason = ""

    pbar = tqdm(total=len(selected), desc="qeval", unit="sample")
    t0 = time.time()
    for i, sample in enumerate(selected):
        prompt = sample["prompt"]
        fast_response = sample["response"]
        cat = sample.get("category", "Unknown")
        record: dict[str, Any] = {
            "index": i,
            "source_index": sample.get("index"),
            "category": cat,
            "prompt": prompt,
            "fast_response": fast_response,
            "fast_model": sample.get("backend_model", fast_model_used),
            "heavy_model": HEAVY_MODEL,
            "judge_model": JUDGE_MODEL,
        }
        try:
            heavy_response = heavy.generate(prompt)
            record["heavy_response"] = heavy_response
        except Exception as exc:  # noqa: BLE001
            sample_errors += 1
            record["error"] = f"heavy_generation: {type(exc).__name__}: {exc}"
            record["trace"] = traceback.format_exc(limit=3)
            per_sample.append(record)
            pbar.update(1)
            continue

        # randomize A/B
        a_is_fast = rng.random() < 0.5
        if a_is_fast:
            resp_a, resp_b = fast_response, heavy_response
        else:
            resp_a, resp_b = heavy_response, fast_response
        record["a_is_fast"] = a_is_fast

        verdict, raw = judge.judge(build_judge_payload(prompt, resp_a, resp_b))
        record["judge_raw"] = raw[:2000]

        if verdict is None:
            judge_failsafes += 1
            record["judge_verdict"] = None
            per_sample.append(record)
            pbar.update(1)
            continue

        # map A/B → fast/heavy
        if a_is_fast:
            fast_acceptable = verdict.a_acceptable
            heavy_acceptable = verdict.b_acceptable
            heavy_preferred = verdict.preferred == "b"
            fast_preferred = verdict.preferred == "a"
        else:
            fast_acceptable = verdict.b_acceptable
            heavy_acceptable = verdict.a_acceptable
            heavy_preferred = verdict.preferred == "a"
            fast_preferred = verdict.preferred == "b"

        # "heavy materially better" = heavy preferred AND margin >= moderate
        material_margins = {"moderate", "significant"}
        heavy_materially_better = heavy_preferred and verdict.margin in material_margins

        record["judge_verdict"] = verdict.model_dump()
        record["fast_acceptable"] = fast_acceptable
        record["heavy_acceptable"] = heavy_acceptable
        record["heavy_preferred"] = heavy_preferred
        record["fast_preferred"] = fast_preferred
        record["heavy_materially_better"] = heavy_materially_better
        record["margin"] = verdict.margin
        margin_counter[verdict.margin] += 1
        cat_breakdown[cat]["n"] += 1
        if fast_acceptable:
            cat_breakdown[cat]["fast_acceptable"] += 1
        if heavy_materially_better:
            cat_breakdown[cat]["heavy_better"] += 1
        completed += 1
        per_sample.append(record)

        spend = heavy.cost_usd() + judge.cost_usd()
        pbar.set_postfix(
            spend=f"${spend:.2f}",
            ok=completed,
            fs=judge_failsafes,
            err=sample_errors,
        )
        pbar.update(1)

        if (i + 1) % 10 == 0 and spend >= MAX_SPEND_USD:
            aborted = True
            abort_reason = f"budget cap ${MAX_SPEND_USD:.2f} hit at sample {i + 1}"
            print(f"\n[abort] {abort_reason}")
            break

        if (judge.malformed_first_attempt + judge.malformed_after_retry) >= 5 and \
                judge.malformed_after_retry / max(completed + judge_failsafes, 1) > 0.05:
            aborted = True
            abort_reason = (
                f"judge malformed-rate > 5% at sample {i + 1} "
                f"(first-attempt: {judge.malformed_first_attempt}, "
                f"after-retry: {judge.malformed_after_retry})"
            )
            print(f"\n[abort] {abort_reason}")
            break

    pbar.close()
    elapsed = time.time() - t0

    n_done = completed
    fast_ok = sum(1 for r in per_sample if r.get("fast_acceptable") is True)
    heavy_better = sum(1 for r in per_sample if r.get("heavy_materially_better") is True)
    routing_wins = sum(
        1 for r in per_sample
        if r.get("fast_acceptable") is True and r.get("heavy_materially_better") is False
    )

    cat_pct: dict[str, dict[str, Any]] = {}
    for cat, d in cat_breakdown.items():
        n = d["n"] or 1
        cat_pct[cat] = {
            "n": d["n"],
            "fast_acceptable_pct": round(d["fast_acceptable"] / n * 100, 2),
            "heavy_better_pct": round(d["heavy_better"] / n * 100, 2),
        }

    spend_heavy = round(heavy.cost_usd(), 6)
    spend_judge = round(judge.cost_usd(), 6)

    result = {
        "run_timestamp": datetime.utcnow().isoformat() + "Z",
        "elapsed_seconds": round(elapsed, 2),
        "source_samples_path": str(samples_path),
        "n_samples_attempted": len(selected),
        "n_samples_completed": n_done,
        "n_judge_failsafes": judge_failsafes,
        "n_sample_errors": sample_errors,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "budget_cap_usd": MAX_SPEND_USD,
        "models": {
            "fast": f"hyperbolic/{fast_model_used}",
            "heavy": f"anthropic/{HEAVY_MODEL}",
            "judge": f"openai/{JUDGE_MODEL}",
        },
        "headline": {
            "fast_acceptable_pct": round(fast_ok / max(n_done, 1) * 100, 2),
            "heavy_materially_better_pct": round(heavy_better / max(n_done, 1) * 100, 2),
            "fast_acceptable_AND_heavy_not_materially_better_pct":
                round(routing_wins / max(n_done, 1) * 100, 2),
            "n_eligible": n_done,
            "n_fast_acceptable": fast_ok,
            "n_heavy_materially_better": heavy_better,
            "n_routing_wins": routing_wins,
        },
        "margin_breakdown": dict(margin_counter),
        "category_breakdown": cat_pct,
        "spend_usd": {
            "heavy_counterfactuals": spend_heavy,
            "judge_calls": spend_judge,
            "total": round(spend_heavy + spend_judge, 6),
        },
        "judge_diagnostics": {
            "malformed_first_attempt": judge.malformed_first_attempt,
            "malformed_after_retry": judge.malformed_after_retry,
            "errors": judge.errors,
        },
        "heavy_diagnostics": {
            "errors": heavy.errors,
        },
        "pricing_per_1m_usd": {
            "heavy_in": HEAVY_IN_PER_M, "heavy_out": HEAVY_OUT_PER_M,
            "judge_in": JUDGE_IN_PER_M, "judge_out": JUDGE_OUT_PER_M,
        },
    }

    ts = datetime.utcnow().strftime("%Y%m%d-%H%M")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"results-{ts}.json"
    out.write_text(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    print(f"[ok] wrote {out}")

    per_path = EVAL_DIR / f"per_sample-{ts}.json"
    per_path.write_text(json.dumps(per_sample, indent=2, default=str, ensure_ascii=False))
    print(f"[ok] wrote {per_path}")

    return result


# --- charts ------------------------------------------------------------------

BG = "#0b0d12"
TEAL = "#00dbb8"
GOLD = "#f5c842"
TEXT = "#e8e8e8"


def _style_axes(ax, fig) -> None:
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_color(TEXT)
        spine.set_linewidth(0.5)
    ax.tick_params(colors=TEXT, labelsize=11)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def render_charts(result: dict[str, Any]) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.weight"] = "500"

    SCREEN_DIR.mkdir(parents=True, exist_ok=True)
    head = result["headline"]
    n = head["n_eligible"]
    models = result["models"]
    date = result["run_timestamp"][:10]

    # acceptability_by_category
    cats = list(result["category_breakdown"].keys())
    cats.sort(key=lambda c: result["category_breakdown"][c]["fast_acceptable_pct"], reverse=True)
    pcts = [result["category_breakdown"][c]["fast_acceptable_pct"] for c in cats]
    ns = [result["category_breakdown"][c]["n"] for c in cats]
    overall = head["fast_acceptable_pct"]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    _style_axes(ax, fig)
    bars = ax.barh(
        [f"{c}  (n={n_})" for c, n_ in zip(cats, ns)],
        pcts,
        color=TEAL,
        edgecolor=BG,
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("% fast-routed responses rated acceptable", fontsize=13, color=TEXT)
    ax.set_title(
        f"Fast-routed responses rated acceptable, by category (n={n})",
        fontsize=20, pad=18, color=TEXT, weight="600",
    )
    fig.text(
        0.5, 0.93,
        f"fast: {models['fast']}  ·  heavy: {models['heavy']}  ·  judge: {models['judge']}  ·  {date}",
        ha="center", fontsize=11, color=TEXT, alpha=0.75,
    )
    ax.axvline(overall, color=GOLD, linestyle="--", linewidth=1.5,
               label=f"overall {overall:.1f}%")
    for bar, pct in zip(bars, pcts):
        ax.text(pct + 1, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%", va="center", color=TEXT, fontsize=11)
    ax.legend(loc="lower right", frameon=False, labelcolor=TEXT, fontsize=12)
    ax.invert_yaxis()
    chart1 = SCREEN_DIR / "acceptability_by_category.png"
    fig.savefig(chart1, dpi=100, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    # headline_funnel
    fast_ok = head["n_fast_acceptable"]
    routing_wins = head["n_routing_wins"]
    heavy_better = head["n_heavy_materially_better"]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    _style_axes(ax, fig)
    labels = [
        "Fast acceptable",
        "Fast acceptable AND\nheavy not materially better",
        "Heavy materially better\n(loss for routing)",
    ]
    values = [fast_ok, routing_wins, heavy_better]
    colors = [TEAL, TEAL, GOLD]
    bars = ax.bar(labels, values, color=colors, edgecolor=BG, width=0.55)
    ax.set_ylim(0, max(n, 1) * 1.1)
    ax.set_ylabel(f"Samples (out of {n})", fontsize=13, color=TEXT)
    ax.set_title(
        f"Pairwise quality eval — {n} fast-routed samples",
        fontsize=20, pad=18, color=TEXT, weight="600",
    )
    fig.text(
        0.5, 0.93,
        f"fast: {models['fast']}  ·  heavy: {models['heavy']}  ·  judge: {models['judge']}  ·  {date}",
        ha="center", fontsize=11, color=TEXT, alpha=0.75,
    )
    for bar, v in zip(bars, values):
        pct = v / max(n, 1) * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(n, 1) * 0.02,
                f"{v}\n({pct:.1f}%)",
                ha="center", color=TEXT, fontsize=14, weight="600")
    chart2 = SCREEN_DIR / "headline_funnel.png"
    fig.savefig(chart2, dpi=100, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    print(f"[ok] wrote {chart1}")
    print(f"[ok] wrote {chart2}")
    return chart1, chart2


def write_summary(result: dict[str, Any]) -> Path:
    head = result["headline"]
    n = head["n_eligible"]
    models = result["models"]
    spend = result["spend_usd"]
    cats = result["category_breakdown"]

    lines: list[str] = []
    lines.append("# npc-mom-router — pairwise quality eval")
    lines.append("")
    lines.append("## Headline")
    lines.append("")
    lines.append(f"- **{head['fast_acceptable_pct']:.1f}%** of fast-routed responses "
                 f"({head['n_fast_acceptable']}/{n}) rated acceptable by an independent judge.")
    lines.append(f"- **{head['heavy_materially_better_pct']:.1f}%** "
                 f"({head['n_heavy_materially_better']}/{n}) cases where the heavy "
                 f"counterfactual was materially better.")
    lines.append(f"- **{head['fast_acceptable_AND_heavy_not_materially_better_pct']:.1f}%** "
                 f"({head['n_routing_wins']}/{n}) net wins for routing — fast was "
                 f"acceptable AND heavy did not provide a materially better answer.")
    lines.append("")
    lines.append("## Methodology")
    lines.append("")
    lines.append(
        f"200 fast-routed prompts were sampled from the {result['source_samples_path'].split('/')[-1]} "
        f"sidecar produced by `benchmarks/cost_savings.py`, balanced across the nine "
        f"`HuggingFaceH4/no_robots` categories proportional to each category's fast-routed count "
        f"in the cost-savings run. For each prompt we generated a heavy counterfactual using "
        f"`{models['heavy']}` (same `max_tokens={MAX_BACKEND_TOKENS}` as the cost-savings run), "
        f"then submitted the original request plus both responses to `{models['judge']}` for a "
        f"pairwise verdict."
    )
    lines.append("")
    lines.append(
        "A/B order is randomized per sample so the judge does not know which response is fast "
        "vs heavy. The judge returns a pydantic-validated JSON object with five fields: "
        "`a_acceptable` (bool), `b_acceptable` (bool), `preferred` (a/b/tie), `margin` "
        "(none/minor/moderate/significant), and `reason` (one sentence). After parsing, the "
        "A/B verdict is mapped back to fast vs heavy. `heavy_materially_better` is computed as "
        "`heavy preferred AND margin >= moderate` — stylistic edges (margin=minor) are not counted "
        "as material wins for the heavy backend. On malformed JSON the judge is retried once with "
        "a stricter `OUTPUT JSON ONLY` preamble; only after a second failure is the sample logged "
        "as a failsafe. The judge runs with `reasoning_effort=minimal` since the rubric is simple."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- **Single judge.** Numbers reflect one model's verdicts. A different judge or "
                 "human raters might rate differently.")
    lines.append("- **No human spot-check.** The per-sample receipts file lets a reader audit "
                 "individual verdicts, but no formal human re-rating was done.")
    lines.append("- **Cross-vendor judging only partially mitigates judge bias.** GPT-5 evaluating "
                 "Sonnet vs. Llama is less collusive than self-evaluation, but a judge can still "
                 "share blind spots with one of the responses.")
    lines.append("- **Coding tasks evaluated as text only.** No execution, no test-suite passes, "
                 "no compiler checks. Judge is reasoning about code correctness from inspection.")
    lines.append("- **Domain coverage = `no_robots` only.** Generalization to retrieval-heavy, "
                 "tool-using, or domain-specific workloads is not measured here.")
    lines.append("")
    lines.append("## Per-category breakdown")
    lines.append("")
    lines.append("| Category | n | fast_acceptable_pct | heavy_better_pct |")
    lines.append("|---|--:|--:|--:|")
    for cat in sorted(cats, key=lambda c: -cats[c]["fast_acceptable_pct"]):
        d = cats[cat]
        lines.append(f"| {cat} | {d['n']} | {d['fast_acceptable_pct']:.1f}% | {d['heavy_better_pct']:.1f}% |")
    lines.append("")
    lines.append("## Spend")
    lines.append("")
    lines.append(f"- Heavy counterfactual generation ({models['heavy']}): ${spend['heavy_counterfactuals']:.4f}")
    lines.append(f"- Judge calls ({models['judge']}): ${spend['judge_calls']:.4f}")
    lines.append(f"- **Total**: ${spend['total']:.4f}")
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("```bash")
    lines.append("export ANTHROPIC_API_KEY=sk-ant-...")
    lines.append("export OPENAI_API_KEY=sk-...")
    lines.append("export HYPERBOLIC_API_KEY=...")
    lines.append("uv run python benchmarks/cost_savings.py        # produces samples-<TS>.json")
    lines.append("uv run python benchmarks/quality_eval/run_eval.py  # uses latest samples-*.json by default")
    lines.append("```")
    lines.append("")
    lines.append("Receipts: see `benchmarks/quality_eval/per_sample-<TS>.json` for the full prompt, "
                 "fast response, heavy response, A/B order, and judge verdict for every sample.")
    lines.append("")

    out = EVAL_DIR / "SUMMARY.md"
    out.write_text("\n".join(lines))
    print(f"[ok] wrote {out}")
    return out


# --- main --------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, default=None,
                    help="Path to samples-*.json (default: latest in benchmarks/)")
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    args = ap.parse_args()

    samples_path = args.samples or find_latest_samples(REPO_ROOT / "benchmarks")
    if samples_path is None or not samples_path.exists():
        print("ERROR: no samples-*.json found. Run benchmarks/cost_savings.py first.",
              file=sys.stderr)
        sys.exit(2)

    result = run_eval(samples_path, args.n)
    render_charts(result)
    write_summary(result)

    print("\n=== headline ===")
    print(json.dumps(result["headline"], indent=2))
    print("\n=== category_breakdown ===")
    print(json.dumps(result["category_breakdown"], indent=2))


if __name__ == "__main__":
    main()
