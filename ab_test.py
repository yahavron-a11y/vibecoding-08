"""Paired permutation A/B test comparing results/A.csv and results/B.csv."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from pathlib import Path
from typing import Any


def paired_permutation_test(
    a_vals: list[float],
    b_vals: list[float],
    n_perms: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    mean_a = statistics.fmean(a_vals)
    mean_b = statistics.fmean(b_vals)
    mean_diff = statistics.fmean(diffs)
    sd_diff = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    effect_size = (mean_diff / sd_diff) if sd_diff > 0 else 0.0

    obs = sum(diffs)
    rng = random.Random(seed)
    ge_count = 0
    for _ in range(n_perms):
        perm = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if perm >= obs - 1e-12:
            ge_count += 1
    p_value = (ge_count + 1) / (n_perms + 1)

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "p_value": p_value,
        "effect_size": effect_size,
    }


def load_by_key(path: Path) -> dict[tuple[str, str, float], dict[str, str]]:
    out: dict[tuple[str, str, float], dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["text"].strip(), row["noise"].strip(), float(row["level"]))
            out[key] = row
    return out


def build_conclusion(res_judge: dict[str, float], res_cos: dict[str, float]) -> str:
    pj, pc = res_judge["p_value"], res_cos["p_value"]
    if pj < 0.05 and pc < 0.05:
        return (
            f"We reject H0 on both metrics (judge_score p = {pj:.4f}, cosine_sim p = {pc:.4f}), "
            f"providing statistically significant evidence that Version B outperforms Version A."
        )
    if pj < 0.05:
        return (
            f"We reject H0 on judge_score (p = {pj:.4f}, mean diff = {res_judge['mean_diff']:+.3f}), "
            f"showing statistically significant improvement by Version B on semantic judging, while "
            f"improvement on cosine_sim was not proven (p = {pc:.4f})."
        )
    if pc < 0.05:
        return (
            f"Improvement of Version B over Version A was not proven on the primary judge_score "
            f"metric (p = {pj:.4f} >= 0.05), though cosine_sim showed a statistically significant "
            f"gain (p = {pc:.4f})."
        )
    return (
        f"Because p >= 0.05 on both judge_score (p = {pj:.4f}) and cosine_sim (p = {pc:.4f}), "
        f"we fail to reject H0: an improvement of Version B over Version A was not statistically proven."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired permutation test for A vs B.")
    parser.add_argument("--a", type=Path, default=Path("results/A.csv"))
    parser.add_argument("--b", type=Path, default=Path("results/B.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/ab.md"))
    parser.add_argument("--perms", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    a_map = load_by_key(args.a)
    b_map = load_by_key(args.b)
    keys = sorted(set(a_map) & set(b_map))
    if not keys:
        raise ValueError("No overlapping (text, noise, level) keys between A and B.")

    metrics_out: dict[str, dict[str, Any]] = {}
    for col in ("judge_score", "cosine_sim"):
        a_vals = [float(a_map[k][col]) for k in keys]
        b_vals = [float(b_map[k][col]) for k in keys]
        metrics_out[col] = paired_permutation_test(a_vals, b_vals, args.perms, args.seed)

    conclusion = build_conclusion(metrics_out["judge_score"], metrics_out["cosine_sim"])

    lines = [
        "# A/B Paired Permutation Test (Version A vs. Version B)",
        "",
        f"- **Paired observations**: n = {len(keys)} (`(text, noise, level)` pairs)",
        "- **Null hypothesis ($H_0$)**: Version B is not better than Version A ($\\mu_{B - A} \\le 0$).",
        f"- **Test**: One-sided paired permutation test ({args.perms:,} random sign flips, `seed={args.seed}`).",
        "",
        "## Results",
        "",
        "| Metric | Mean A | Mean B | Mean Diff (B − A) | SD Diff | One-sided p | Effect Size (d = mean/sd) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for col in ("judge_score", "cosine_sim"):
        r = metrics_out[col]
        lines.append(
            f"| `{col}` | {r['mean_a']:.4f} | {r['mean_b']:.4f} | {r['mean_diff']:+.4f} | "
            f"{r['sd_diff']:.4f} | {r['p_value']:.4f} | {r['effect_size']:+.4f} |"
        )

    lines.extend(["", "## Conclusion", "", conclusion, ""])
    args.out.write_text("\n".join(lines), encoding="utf-8")

    for col, r in metrics_out.items():
        print(
            f"{col}: mean_A={r['mean_a']:.4f}, mean_B={r['mean_b']:.4f}, "
            f"diff={r['mean_diff']:+.4f}, p={r['p_value']:.4f}, d={r['effect_size']:+.4f}"
        )
    print(f"Saved report to {args.out}")
    print(f"Conclusion: {conclusion}")


if __name__ == "__main__":
    main()
