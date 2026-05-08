"""Cost-savings benchmark for npc-mom-router.

Runs a 1,000-prompt mixed workload from HuggingFaceH4/no_robots through a
ZeroShot-style router (Anthropic Haiku 4.5) with two backends:
  - fast:  Groq llama-3.3-70b-versatile
  - heavy: Anthropic claude-sonnet-4-5

Outputs:
  benchmarks/results-<YYYYMMDD-HHMM>.json
  benchmarks/screenshots/routing_split.png
  benchmarks/screenshots/cost_comparison.png
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic as anthropic_sdk
from tqdm import tqdm

from npc_mom_router import BackendConfig, MoMClient
from npc_mom_router.router.base import Router  # noqa: F401  (interface ref)
from npc_mom_router.router.prompts import ROUTING_SYSTEM_PROMPT
from npc_mom_router.schema import parse_routing_response
from npc_mom_router.types import RoutingDecision

# --- config ------------------------------------------------------------------

ROUTER_MODEL = "claude-haiku-4-5"
# Hyperbolic serverless inference for Llama 3.3 70B (matches the spec'd model;
# Groq free-tier 70B was capped at 100k TPD so we use Hyperbolic instead).
FAST_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
FAST_BASE_URL = "https://api.hyperbolic.xyz/v1"
HEAVY_MODEL = "claude-sonnet-4-5"

# pricing per 1M tokens (USD)
ROUTER_IN_PER_M = 1.00
ROUTER_OUT_PER_M = 5.00
FAST_IN_PER_M = 0.40   # Hyperbolic Llama-3.3-70B-Instruct flat rate
FAST_OUT_PER_M = 0.40
HEAVY_IN_PER_M = 3.00
HEAVY_OUT_PER_M = 15.00

MAX_SPEND_USD = 15.0
TARGET_PROMPTS = 1000
MAX_BACKEND_TOKENS = 1024
SAMPLE_SEED = 42
INTER_REQUEST_SLEEP = 0.4  # smooth load to stay under Groq free-tier TPM

CATEGORIES = [
    "Open QA",
    "Brainstorm",
    "Generation",
    "Rewrite",
    "Summarize",
    "Classify",
    "Coding",
    "Closed QA",
    "Chat",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
SCREEN_DIR = BENCH_DIR / "screenshots"
CACHE_DIR = BENCH_DIR / ".cache"


# --- router ------------------------------------------------------------------


class CostTrackingHaikuRouter:
    """ZeroShot router that uses Anthropic Haiku and tracks per-call token usage."""

    def __init__(self, api_key: str, model: str = ROUTER_MODEL) -> None:
        self._client = anthropic_sdk.Anthropic(api_key=api_key, timeout=20.0)
        self._model = model
        self.calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.failsafe_count: int = 0
        self.malformed_samples: list[str] = []  # keep first few for debugging
        self.errors: int = 0

    def cost_usd(self) -> float:
        return (
            self.input_tokens * ROUTER_IN_PER_M / 1_000_000
            + self.output_tokens * ROUTER_OUT_PER_M / 1_000_000
        )

    def _user_text(self, messages: list[dict[str, Any]]) -> str:
        return " ".join(
            m["content"] for m in messages if m.get("role") == "user" and m.get("content")
        )

    def route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        self.calls += 1
        try:
            msg = self._client.messages.create(
                model=self._model,
                max_tokens=64,
                temperature=0.0,
                system=ROUTING_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": self._user_text(messages)}],
            )
            self.input_tokens += msg.usage.input_tokens
            self.output_tokens += msg.usage.output_tokens
            text = msg.content[0].text if msg.content else ""
            decision = parse_routing_response(text)
            if decision.reason == "router_failsafe":
                self.failsafe_count += 1
                if len(self.malformed_samples) < 5:
                    self.malformed_samples.append(text)
            return decision
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.failsafe_count += 1
            if len(self.malformed_samples) < 5:
                self.malformed_samples.append(f"<exception: {type(exc).__name__}: {exc}>")
            return RoutingDecision(route="heavy", reason="router_failsafe")

    async def async_route(self, messages: list[dict[str, Any]]) -> RoutingDecision:
        # not used in this sync benchmark
        return self.route(messages)


# --- data --------------------------------------------------------------------


def load_balanced_prompts(target: int = TARGET_PROMPTS) -> list[dict[str, Any]]:
    """Load `target` prompts from no_robots, balanced across CATEGORIES."""
    from datasets import load_dataset

    rng = random.Random(SAMPLE_SEED)
    per_cat = target // len(CATEGORIES)
    extra = target - per_cat * len(CATEGORIES)

    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for split in ("test", "train"):
        try:
            ds = load_dataset(
                "HuggingFaceH4/no_robots",
                split=split,
                cache_dir=str(CACHE_DIR),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not load split {split}: {exc}", file=sys.stderr)
            continue
        for row in ds:
            cat = row.get("category")
            if cat in CATEGORIES:
                pools[cat].append(row)

    selected: list[dict[str, Any]] = []
    cat_quotas = {c: per_cat for c in CATEGORIES}
    for c in CATEGORIES[:extra]:
        cat_quotas[c] += 1

    for cat in CATEGORIES:
        pool = pools.get(cat, [])
        rng.shuffle(pool)
        take = min(cat_quotas[cat], len(pool))
        selected.extend(pool[:take])

    # if undersized, top up from any category
    if len(selected) < target:
        all_remaining = [
            r
            for cat in CATEGORIES
            for r in pools.get(cat, [])[cat_quotas.get(cat, 0):]
        ]
        rng.shuffle(all_remaining)
        selected.extend(all_remaining[: target - len(selected)])

    rng.shuffle(selected)
    return selected[:target]


def first_user_message(row: dict[str, Any]) -> str | None:
    msgs = row.get("messages") or []
    for m in msgs:
        if m.get("role") == "user" and (m.get("content") or "").strip():
            return m["content"]
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    return None


# --- runner ------------------------------------------------------------------


def build_client(anthropic_key: str, fast_key: str) -> tuple[MoMClient, CostTrackingHaikuRouter]:
    router = CostTrackingHaikuRouter(api_key=anthropic_key)
    client = MoMClient(
        router=router,  # type: ignore[arg-type]
        backends={
            "fast": BackendConfig(
                kind="oai_compat",
                base_url=FAST_BASE_URL,
                api_key=fast_key,
                model=FAST_MODEL,
                cost_per_1m_input=FAST_IN_PER_M,
                cost_per_1m_output=FAST_OUT_PER_M,
            ),
            "heavy": BackendConfig(
                kind="anthropic",
                api_key=anthropic_key,
                model=HEAVY_MODEL,
                cost_per_1m_input=HEAVY_IN_PER_M,
                cost_per_1m_output=HEAVY_OUT_PER_M,
            ),
        },
    )
    return client, router


_RETRY_AFTER_RE = __import__("re").compile(
    r"try again in (?:([0-9]+)m)?([0-9.]+)s", __import__("re").IGNORECASE
)


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Honor `try again in [Nm]Ms.Ss` from Groq 429 messages; otherwise exponential."""
    msg = str(exc)
    m = _RETRY_AFTER_RE.search(msg)
    if m:
        try:
            mins = int(m.group(1) or 0)
            secs = float(m.group(2))
            return min(mins * 60 + secs + 1.0, 120.0)
        except ValueError:
            pass
    return min(5.0 * (2 ** attempt), 60.0)


def run_with_retry(
    client: MoMClient, messages: list[dict[str, Any]], max_retries: int = 5
) -> Any:
    """Backoff for transient backend errors (esp. Groq 429)."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(model="auto", messages=messages,
                                                  max_tokens=MAX_BACKEND_TOKENS)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            err = str(exc).lower()
            transient = ("429" in err or "rate" in err or "overloaded" in err
                         or "timeout" in err or "connection" in err
                         or "503" in err or "502" in err or "504" in err)
            if attempt < max_retries and transient:
                wait = _retry_delay(exc, attempt)
                print(f"[retry] attempt {attempt + 1}/{max_retries} sleeping {wait:.1f}s: {err[:120]}",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            raise
    if last_exc is not None:
        raise last_exc


def run_benchmark() -> dict[str, Any]:
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    fast_key = os.environ.get("HYPERBOLIC_API_KEY", "").strip()
    if not anthropic_key or not anthropic_key.startswith("sk-"):
        print("ERROR: ANTHROPIC_API_KEY missing or invalid", file=sys.stderr)
        sys.exit(2)
    if not fast_key:
        print("ERROR: HYPERBOLIC_API_KEY missing", file=sys.stderr)
        sys.exit(2)

    print(f"[info] loading {TARGET_PROMPTS} balanced prompts from HuggingFaceH4/no_robots ...")
    rows = load_balanced_prompts(TARGET_PROMPTS)
    print(f"[info] loaded {len(rows)} prompts")
    cat_counts = Counter(r.get("category") for r in rows)
    for c, n in cat_counts.most_common():
        print(f"        {c:>12}: {n}")

    client, router = build_client(anthropic_key, fast_key)

    routing_breakdown: Counter[str] = Counter()
    category_breakdown: dict[str, Counter[str]] = defaultdict(Counter)
    samples: list[dict[str, Any]] = []  # full prompt+response capture for downstream eval
    completed = 0
    errors = 0
    error_log: list[dict[str, Any]] = []
    aborted = False
    abort_reason = ""

    pbar = tqdm(total=len(rows), desc="bench", unit="req")
    t0 = time.time()
    ckpt_path = BENCH_DIR / ".cache" / "checkpoint.json"

    def _snapshot() -> dict[str, Any]:
        ls = client.ledger.summary()
        return {
            "completed": completed,
            "errors": errors,
            "ledger_summary": ls,
            "router_cost_usd": router.cost_usd(),
            "router_calls": router.calls,
            "router_failsafe_count": router.failsafe_count,
            "routing_breakdown": dict(routing_breakdown),
            "category_breakdown": {k: dict(v) for k, v in category_breakdown.items()},
        }

    for i, row in enumerate(rows):
        prompt = first_user_message(row)
        cat = row.get("category", "Unknown")
        if not prompt:
            errors += 1
            error_log.append({"index": i, "category": cat, "error": "no_user_message"})
            pbar.update(1)
            continue
        try:
            resp = run_with_retry(client, [{"role": "user", "content": prompt}])
            route = getattr(getattr(resp, "_mom", None), "route", "unknown")
            reason = getattr(getattr(resp, "_mom", None), "reason", "")
            routing_breakdown[route] += 1
            category_breakdown[cat][route] += 1
            if reason == "router_failsafe":
                routing_breakdown["router_failsafe"] += 1
            completed += 1
            try:
                content = resp.choices[0].message.content or ""
            except Exception:  # noqa: BLE001
                content = ""
            backend_used = (
                FAST_MODEL if route == "fast"
                else HEAVY_MODEL if route == "heavy"
                else HEAVY_MODEL
            )
            samples.append({
                "index": i,
                "category": cat,
                "route": route,
                "reason": reason,
                "backend_model": backend_used,
                "prompt": prompt,
                "response": content,
            })
        except Exception as exc:  # noqa: BLE001
            errors += 1
            error_log.append(
                {
                    "index": i,
                    "category": cat,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc(limit=3),
                }
            )

        backend_cost = client.ledger.summary()["total_cost_usd"]
        router_cost = router.cost_usd()
        total_spend = backend_cost + router_cost
        pbar.set_postfix(
            spend=f"${total_spend:.3f}",
            fast=routing_breakdown["fast"],
            heavy=routing_breakdown["heavy"],
            err=errors,
        )
        pbar.update(1)
        if (i + 1) % 100 == 0:
            ckpt_path.write_text(json.dumps(_snapshot(), indent=2, default=str))
            (BENCH_DIR / ".cache" / "samples_partial.json").write_text(
                json.dumps(samples, indent=2, default=str, ensure_ascii=False)
            )
        if INTER_REQUEST_SLEEP > 0:
            time.sleep(INTER_REQUEST_SLEEP)

        if total_spend >= MAX_SPEND_USD:
            aborted = True
            abort_reason = f"budget cap ${MAX_SPEND_USD:.2f} hit at request {i + 1}"
            print(f"\n[abort] {abort_reason}")
            break

        # router-malformed early-stop signal
        if router.calls >= 100 and router.failsafe_count / router.calls > 0.05:
            aborted = True
            abort_reason = (
                f"router malformed-rate {router.failsafe_count}/{router.calls} > 5% at request {i + 1}"
            )
            print(f"\n[abort] {abort_reason}")
            print("[abort] sample router outputs:")
            for s in router.malformed_samples:
                print(f"    {s!r}")
            break

    pbar.close()
    elapsed = time.time() - t0

    ledger_summary = client.ledger.summary()
    backend_cost = ledger_summary["total_cost_usd"]
    router_cost = router.cost_usd()
    total_cost = backend_cost + router_cost

    # cost-if-always-heavy = backend savings + actual backend cost, then add router overhead
    always_heavy = backend_cost + ledger_summary["savings_vs_always_heavy_usd"]
    savings_usd = always_heavy - total_cost
    savings_pct = (savings_usd / always_heavy * 100.0) if always_heavy > 0 else 0.0

    result = {
        "run_timestamp": datetime.utcnow().isoformat() + "Z",
        "elapsed_seconds": round(elapsed, 2),
        "total_requests_attempted": len(rows),
        "total_requests_completed": completed,
        "total_errors": errors,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "budget_cap_usd": MAX_SPEND_USD,
        "ledger_summary": ledger_summary,
        "router_cost_usd": round(router_cost, 6),
        "router_calls": router.calls,
        "router_input_tokens": router.input_tokens,
        "router_output_tokens": router.output_tokens,
        "router_failsafe_count": router.failsafe_count,
        "router_errors": router.errors,
        "total_cost_usd_router_plus_backend": round(total_cost, 6),
        "cost_if_always_heavy_usd": round(always_heavy, 6),
        "savings_usd": round(savings_usd, 6),
        "savings_pct": round(savings_pct, 2),
        "routing_breakdown": dict(routing_breakdown),
        "category_breakdown": {
            k: dict(v) for k, v in category_breakdown.items()
        },
        "category_input_counts": dict(cat_counts),
        "models": {
            "router": ROUTER_MODEL,
            "fast": f"hyperbolic/{FAST_MODEL}",
            "heavy": f"anthropic/{HEAVY_MODEL}",
        },
        "pricing_per_1m_usd": {
            "router_in": ROUTER_IN_PER_M,
            "router_out": ROUTER_OUT_PER_M,
            "fast_in": FAST_IN_PER_M,
            "fast_out": FAST_OUT_PER_M,
            "heavy_in": HEAVY_IN_PER_M,
            "heavy_out": HEAVY_OUT_PER_M,
        },
        "errors_first_10": error_log[:10],
    }

    ts = datetime.utcnow().strftime("%Y%m%d-%H%M")
    out_path = BENCH_DIR / f"results-{ts}.json"
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"\n[ok] wrote {out_path}")

    # also dump the per-request ledger
    client.ledger.dump(BENCH_DIR / f"ledger-{ts}.json")

    # sidecar with prompts + responses for downstream quality eval
    samples_path = BENCH_DIR / f"samples-{ts}.json"
    samples_path.write_text(json.dumps(samples, indent=2, default=str, ensure_ascii=False))
    print(f"[ok] wrote {samples_path}")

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

    rb = result["routing_breakdown"]
    fast_n = rb.get("fast", 0)
    heavy_n = rb.get("heavy", 0)
    failsafe_n = rb.get("router_failsafe", 0)
    total = fast_n + heavy_n
    completed = result["total_requests_completed"]
    models = result["models"]
    date = result["run_timestamp"][:10]

    # Chart 1: routing split (horizontal stacked bar)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    _style_axes(ax, fig)
    ax.barh([0], [fast_n], color=TEAL, edgecolor=BG, label=f"fast ({fast_n})")
    ax.barh([0], [heavy_n], left=[fast_n], color=GOLD, edgecolor=BG, label=f"heavy ({heavy_n})")
    ax.set_yticks([])
    ax.set_xlim(0, max(total, 1))
    ax.set_xlabel("Requests", fontsize=13, color=TEXT)
    ax.set_title(
        f"Routing split across {completed} mixed-workload requests",
        fontsize=20,
        pad=18,
        color=TEXT,
        weight="600",
    )
    fig.text(
        0.5,
        0.86,
        f"router: {models['router']}  ·  fast: {models['fast']}  ·  heavy: {models['heavy']}  ·  {date}",
        ha="center",
        fontsize=11,
        color=TEXT,
        alpha=0.75,
    )
    if total > 0:
        ax.text(
            fast_n / 2,
            0,
            f"{fast_n} fast\n({fast_n / total * 100:.1f}%)",
            ha="center",
            va="center",
            color=BG,
            fontsize=15,
            weight="700",
        )
        ax.text(
            fast_n + heavy_n / 2,
            0,
            f"{heavy_n} heavy\n({heavy_n / total * 100:.1f}%)",
            ha="center",
            va="center",
            color=BG,
            fontsize=15,
            weight="700",
        )
    if failsafe_n:
        fig.text(
            0.5,
            0.05,
            f"router failsafes: {failsafe_n} ({failsafe_n / max(result['router_calls'], 1) * 100:.2f}%)",
            ha="center",
            fontsize=10,
            color=TEXT,
            alpha=0.6,
        )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        labelcolor=TEXT,
        fontsize=12,
    )
    chart1 = SCREEN_DIR / "routing_split.png"
    fig.savefig(chart1, dpi=100, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: cost comparison (two bars)
    actual = result["total_cost_usd_router_plus_backend"]
    always_heavy = result["cost_if_always_heavy_usd"]
    savings = result["savings_usd"]
    savings_pct = result["savings_pct"]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    _style_axes(ax, fig)
    bars = ax.bar(
        ["Actual cost (routed)", "Cost if always heavy"],
        [actual, always_heavy],
        color=[TEAL, GOLD],
        edgecolor=BG,
        width=0.55,
    )
    ymax = max(actual, always_heavy) * 1.25 if always_heavy > 0 else 1.0
    ax.set_ylim(0, ymax)
    ax.set_ylabel("USD", fontsize=13, color=TEXT)
    ax.set_title(
        f"Cost on {completed} mixed-workload requests",
        fontsize=20,
        pad=18,
        color=TEXT,
        weight="600",
    )
    fig.text(
        0.5,
        0.88,
        f"router: {models['router']}  ·  fast: {models['fast']}  ·  heavy: {models['heavy']}  ·  {date}",
        ha="center",
        fontsize=11,
        color=TEXT,
        alpha=0.75,
    )
    for bar, val in zip(bars, [actual, always_heavy]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.02,
            f"${val:.4f}",
            ha="center",
            color=TEXT,
            fontsize=14,
            weight="600",
        )
    ax.text(
        0.5,
        0.5,
        f"Savings: ${savings:.4f}\n({savings_pct:.1f}%)",
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=TEAL,
        fontsize=28,
        weight="700",
        bbox=dict(boxstyle="round,pad=0.6", facecolor=BG, edgecolor=TEAL, linewidth=1.5),
    )
    chart2 = SCREEN_DIR / "cost_comparison.png"
    fig.savefig(chart2, dpi=100, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    print(f"[ok] wrote {chart1}")
    print(f"[ok] wrote {chart2}")
    return chart1, chart2


# --- main --------------------------------------------------------------------


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    SCREEN_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    result = run_benchmark()
    render_charts(result)

    print("\n=== final summary ===")
    print(json.dumps(
        {
            k: result[k]
            for k in (
                "total_requests_attempted",
                "total_requests_completed",
                "total_errors",
                "aborted",
                "abort_reason",
                "ledger_summary",
                "router_cost_usd",
                "router_calls",
                "router_failsafe_count",
                "total_cost_usd_router_plus_backend",
                "cost_if_always_heavy_usd",
                "savings_usd",
                "savings_pct",
                "routing_breakdown",
                "category_breakdown",
            )
        },
        indent=2,
        default=str,
    ))


if __name__ == "__main__":
    main()
