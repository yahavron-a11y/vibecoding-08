# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
# ]
# ///
"""Plot mean translation quality metrics across character and word noise levels."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_means(csv_path: Path) -> dict[str, dict[float, dict[str, float]]]:
    buckets: dict[tuple[str, float], list[tuple[float, float, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            noise = row["noise"].strip()
            level = float(row["level"])
            cos = float(row["cosine_sim"])
            lev = float(row["levenshtein_sim"])
            j_norm = float(row["judge_score"]) / 5.0
            buckets[(noise, level)].append((cos, lev, j_norm))

    def avg(items: list[tuple[float, float, float]]) -> dict[str, float]:
        n = len(items)
        return {
            "cosine_sim": sum(x[0] for x in items) / n,
            "levenshtein_sim": sum(x[1] for x in items) / n,
            "judge_score/5": sum(x[2] for x in items) / n,
        }

    result: dict[str, dict[float, dict[str, float]]] = {"char": {}, "word": {}}
    baseline = buckets.get(("none", 0.0))
    if baseline:
        b_avg = avg(baseline)
        result["char"][0.0] = b_avg
        result["word"][0.0] = b_avg

    for (noise, level), items in buckets.items():
        if noise in result:
            result[noise][level] = avg(items)
    return result


def plot_noise(csv_path: Path, out_path: Path, title: str | None = None) -> None:
    means = load_means(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    panels = [("char", "Character Noise"), ("word", "Word Noise")]
    metrics = [
        ("cosine_sim", "cosine_sim", "o", "#1f77b4"),
        ("levenshtein_sim", "levenshtein_sim", "s", "#ff7f0e"),
        ("judge_score/5", "judge_score / 5", "^", "#2ca02c"),
    ]

    for ax, (key, panel_title) in zip(axes, panels):
        levels = sorted(means[key].keys())
        xs = [lvl * 100.0 for lvl in levels]
        for mkey, label, marker, color in metrics:
            ys = [means[key][lvl][mkey] for lvl in levels]
            ax.plot(xs, ys, marker=marker, linewidth=2.2, markersize=7, label=label, color=color)
        ax.set_title(panel_title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Noise Level (%)")
        ax.set_xlim(-2, 42)
        ax.set_xticks([0, 20, 40])
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="lower left", frameon=True)

    axes[0].set_ylabel("Mean Score (0–1)")
    fig.suptitle(
        title or f"Translation Robustness Under Noise ({csv_path.stem})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot noise evaluation results.")
    parser.add_argument("--input", type=Path, default=Path("results/A.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/noise-A.png"))
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()
    plot_noise(args.input, args.output, args.title)


if __name__ == "__main__":
    main()
