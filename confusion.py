# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
# ]
# ///
"""Compute confusion matrices comparing LLM judge and cosine threshold vs human labels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def _to_bool(val: str) -> bool:
    return val.strip().lower() in ("yes", "true", "1", "y")


def compute_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    total = len(y_true)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": acc, "precision": prec, "recall": rec,
    }


def save_plot(m_judge: dict[str, Any], m_cos: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    specs = [
        (axes[0], "LLM Judge (meaning_preserved)", m_judge),
        (axes[1], "Cosine Similarity (>= 0.85)", m_cos),
    ]
    for ax, title, m in specs:
        grid = [[m["TP"], m["FN"]], [m["FP"], m["TN"]]]
        labels = [["TP", "FN"], ["FP", "TN"]]
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(1, sum(grid[0]) + sum(grid[1])))
        for r in range(2):
            for c in range(2):
                val = grid[r][c]
                color = "white" if val > (m["TP"] + m["FP"] + m["FN"] + m["TN"]) * 0.45 else "black"
                ax.text(
                    c, r, f"{labels[r][c]}\n{val}",
                    ha="center", va="center", fontsize=13, fontweight="bold", color=color,
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Yes", "Pred: No"])
        ax.set_yticklabels(["Human: Yes", "Human: No"])
        ax.set_xlabel(
            f"Acc={m['accuracy']:.2f} | Prec={m['precision']:.2f} | Rec={m['recall']:.2f}",
            fontsize=10,
            labelpad=8,
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Confusion Matrices vs. Blind Human Labels (n=10)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def save_markdown(
    joined: list[dict[str, Any]],
    m_judge: dict[str, Any],
    m_cos: dict[str, Any],
    out_md: Path,
) -> str:
    if m_judge["accuracy"] > m_cos["accuracy"]:
        winner = (
            f"The **LLM Judge (`meaning_preserved`)** agrees more with the human labels "
            f"(accuracy {m_judge['accuracy']:.2%} vs. {m_cos['accuracy']:.2%})."
        )
    elif m_cos["accuracy"] > m_judge["accuracy"]:
        winner = (
            f"**Cosine similarity (`>= 0.85`)** agrees more with the human labels "
            f"(accuracy {m_cos['accuracy']:.2%} vs. {m_judge['accuracy']:.2%})."
        )
    else:
        winner = (
            f"Both predictors tie on accuracy ({m_judge['accuracy']:.2%}); "
            f"LLM Judge precision/recall = {m_judge['precision']:.2%}/{m_judge['recall']:.2%} vs. "
            f"Cosine precision/recall = {m_cos['precision']:.2%}/{m_cos['recall']:.2%}."
        )

    lines = [
        "# Confusion Matrix Evaluation (Version A vs. Blind Human Labels)",
        "",
        "Positive class = **meaning kept** (`human_kept == yes`).",
        "",
        "## Summary Metrics",
        "",
        "| Predictor | TP | FP | FN | TN | Accuracy | Precision | Recall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| LLM Judge (`meaning_preserved`) | {m_judge['TP']} | {m_judge['FP']} | "
            f"{m_judge['FN']} | {m_judge['TN']} | {m_judge['accuracy']:.3f} | "
            f"{m_judge['precision']:.3f} | {m_judge['recall']:.3f} |"
        ),
        (
            f"| Cosine (`cosine_sim >= 0.85`) | {m_cos['TP']} | {m_cos['FP']} | "
            f"{m_cos['FN']} | {m_cos['TN']} | {m_cos['accuracy']:.3f} | "
            f"{m_cos['precision']:.3f} | {m_cos['recall']:.3f} |"
        ),
        "",
        "## Confusion Matrices",
        "",
        "### 1. LLM Judge (`meaning_preserved`) vs. Human",
        "",
        "| | Pred: Yes | Pred: No |",
        "| :--- | :---: | :---: |",
        f"| **Human: Yes** | TP = {m_judge['TP']} | FN = {m_judge['FN']} |",
        f"| **Human: No** | FP = {m_judge['FP']} | TN = {m_judge['TN']} |",
        "",
        "### 2. Cosine Similarity (`>= 0.85`) vs. Human",
        "",
        "| | Pred: Yes | Pred: No |",
        "| :--- | :---: | :---: |",
        f"| **Human: Yes** | TP = {m_cos['TP']} | FN = {m_cos['FN']} |",
        f"| **Human: No** | FP = {m_cos['FP']} | TN = {m_cos['TN']} |",
        "",
        "## Per-Row Breakdown",
        "",
        "| id | human_kept | judge (`meaning_preserved`) | `cosine_sim` | `cosine >= 0.85` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in joined:
        lines.append(
            f"| `{r['id']}` | {r['human_kept']} | {r['judge_pred']} | "
            f"{r['cosine_sim']:.3f} | {r['cos_pred']} |"
        )
    lines.extend(["", "## Conclusion", "", winner, ""])
    content = "\n".join(lines)
    out_md.write_text(content, encoding="utf-8")
    return winner


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute confusion matrices vs human labels.")
    parser.add_argument("--human", type=Path, default=Path("results/human.csv"))
    parser.add_argument("--results", type=Path, default=Path("results/A.csv"))
    parser.add_argument("--out-md", type=Path, default=Path("results/confusion.md"))
    parser.add_argument("--out-png", type=Path, default=Path("results/confusion.png"))
    args = parser.parse_args()

    a_by_id: dict[str, dict[str, str]] = {}
    with args.results.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = f"{row['text']}_{row['noise']}_{row['level']}"
            a_by_id[key] = row

    joined: list[dict[str, Any]] = []
    y_true: list[bool] = []
    y_judge: list[bool] = []
    y_cos: list[bool] = []

    with args.human.open("r", encoding="utf-8", newline="") as fh:
        for hrow in csv.DictReader(fh):
            rid = hrow["id"].strip()
            arow = a_by_id[rid]
            h_bool = _to_bool(hrow["human_kept"])
            j_bool = _to_bool(arow["meaning_preserved"])
            cos_val = float(arow["cosine_sim"])
            c_bool = cos_val >= 0.85
            y_true.append(h_bool)
            y_judge.append(j_bool)
            y_cos.append(c_bool)
            joined.append({
                "id": rid,
                "human_kept": "yes" if h_bool else "no",
                "judge_pred": "yes" if j_bool else "no",
                "cosine_sim": cos_val,
                "cos_pred": "yes" if c_bool else "no",
            })

    m_judge = compute_metrics(y_true, y_judge)
    m_cos = compute_metrics(y_true, y_cos)
    save_plot(m_judge, m_cos, args.out_png)
    winner = save_markdown(joined, m_judge, m_cos, args.out_md)

    print("LLM Judge:", m_judge)
    print("Cosine >= 0.85:", m_cos)
    print(winner)


if __name__ == "__main__":
    main()
