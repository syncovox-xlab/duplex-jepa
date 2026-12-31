"""Unified 6-track evaluator, Cross-Branch Leakage Probe, and Go/No-Go gate checker
for Duplex-World-Bench v0.1.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def levenshtein_distance(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def compute_cer(refs: list[str], hyps: list[str]) -> float:
    total_edits = 0
    total_chars = 0
    for r, h in zip(refs, hyps):
        r_chars = list(r.replace(" ", ""))
        h_chars = list(h.replace(" ", ""))
        total_edits += levenshtein_distance(r_chars, h_chars)
        total_chars += max(len(r_chars), 1)
    return total_edits / max(total_chars, 1)


def compute_entity_em(entity_lists: list[list[str]], hyps: list[str]) -> float:
    total = 0
    hits = 0
    for entities, hyp in zip(entity_lists, hyps):
        for ent in entities:
            total += 1
            if ent in hyp:
                hits += 1
    return hits / max(total, 1)


def compute_zero_hallucination(hyps: list[str], durations_sec: list[float]) -> dict[str, float]:
    zero_pass = sum(1 for h in hyps if len(h.strip()) == 0) / max(len(hyps), 1)
    total_chars = sum(len(h.strip()) for h in hyps)
    total_hours = sum(durations_sec) / 3600.0
    return {
        "zero_hallucination_pass_rate": round(zero_pass, 4),
        "false_chars_per_hour": round(total_chars / max(total_hours, 1e-6), 2),
    }


def compute_pareto_auc(patience_rates: list[float], fast_barge_rates: list[float]) -> float:
    """Area under the Track 4 (digit-recitation patience vs. fast-barge-in <320ms) Pareto curve."""
    pts = sorted(zip(patience_rates, fast_barge_rates), key=lambda x: x[0])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    if len(xs) < 2:
        return float(xs[0] * ys[0]) if len(xs) == 1 else 0.0
    return float(getattr(np, "trapezoid", np.trapz)(ys, xs))


def run_leakage_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    epochs: int = 80,
    lr: float = 1e-2,
    seed: int = 2026,
) -> dict[str, float]:
    """Train a frozen-feature linear probe to measure cross-branch information leakage.

    Lower accuracy (closer to random chance 1 / num_classes) indicates cleaner disentanglement:
      - z_target -> background event class (should be near random)
      - z_events / z_other -> target speaker ID (should be near random)
    """
    torch.manual_seed(seed)
    n, d = features.shape
    perm = torch.randperm(n)
    split = max(int(0.8 * n), 1)
    train_x, val_x = features[perm[:split]], features[perm[split:]]
    train_y, val_y = labels[perm[:split]], labels[perm[split:]]
    if len(val_x) == 0:
        val_x, val_y = train_x, train_y

    probe = nn.Linear(d, num_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(probe(train_x), train_y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = probe(val_x).argmax(dim=-1)
        acc = float((preds == val_y).float().mean().item())

    chance = 1.0 / max(num_classes, 1)
    return {
        "probe_val_acc": round(acc, 4),
        "random_chance": round(chance, 4),
        "leakage_above_chance": round(max(0.0, acc - chance), 4),
    }


def check_go_nogo_gates(metrics: dict[str, float], baseline: dict[str, float]) -> dict[str, Any]:
    """Check design specificationpilot Go/No-Go thresholds."""
    gates = {
        "1_clean_cer_delta_le_0.5pct": (metrics["clean_cer"] - baseline["clean_cer"]) <= 0.005,
        "2_overlap_cer_rel_drop_ge_20pct": (
            (baseline["overlap_cer"] - metrics["overlap_cer"]) / max(baseline["overlap_cer"], 1e-6)
        )
        >= 0.20,
        "3_key_sed_map_ge_0.65": metrics["sed_map"] >= 0.65,
        "4_lead_time_ge_160ms": metrics["lead_time_ms"] >= 160.0,
        "5_tv_bystander_far_rel_drop_ge_40pct": (
            (baseline["tv_far"] - metrics["tv_far"]) / max(baseline["tv_far"], 1e-6)
        )
        >= 0.40,
        "6_leakage_above_chance_le_0.10": metrics["leakage_above_chance"] <= 0.10,
    }
    return {
        "all_passed": all(gates.values()),
        "gates": gates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Duplex-World-Bench v0.1.0")
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--run-leakage-smoke", action="store_true")
    args = parser.parse_args()

    summary_path = args.bench_dir / "benchmark_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run build_bench.py first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "bench_dir": str(args.bench_dir),
        "tracks_found": list(summary.get("tracks", {}).keys()),
    }

    if args.run_leakage_smoke:
        rng = torch.Generator().manual_seed(2026)
        # Disentangled synthetic check: random features vs labels should yield ~chance accuracy
        z_target_dummy = torch.randn(200, 64, generator=rng)
        event_labels = torch.randint(0, 10, (200,), generator=rng)
        report["leakage_probe_smoke"] = run_leakage_probe(
            z_target_dummy, event_labels, num_classes=10, epochs=50
        )

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
