# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "sentence-transformers",
#   "rapidfuzz",
# ]
# ///
"""Run the EN->FR->HE->EN translation & QA judge grid for version A or B."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from agy_client import call_agy, find_agy, parse_judge_json
from judge_tools import compare_texts
from noise import char_noise, word_noise

CONDITIONS = [("none", 0.0), ("char", 0.2), ("char", 0.4), ("word", 0.2), ("word", 0.4)]
CSV_FIELDS = [
    "text", "noise", "level", "cosine_sim", "levenshtein_sim",
    "judge_score", "meaning_preserved",
    "input_tokens", "output_tokens", "cost_usd", "seconds",
]
_METRICS_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()


def apply_noise(text: str, noise_type: str, level: float, seed: int) -> str:
    if noise_type == "char":
        return char_noise(text, level, seed)
    return word_noise(text, level, seed) if noise_type == "word" else text


def run_one(
    text_path: Path, noise_type: str, level: float, seed: int,
    prompts: dict[str, str], trans_model: str, judge_model: str, log_path: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    original = text_path.read_text(encoding="utf-8").strip()
    noisy = apply_noise(original, noise_type, level, seed)

    r_fr = call_agy(prompts["fr"], f"Text:\n{noisy}", trans_model)
    r_he = call_agy(prompts["he"], f"Text:\n{r_fr.text}", trans_model)
    r_en = call_agy(prompts["en"], f"Text:\n{r_he.text}", trans_model)

    with _METRICS_LOCK:
        metrics = compare_texts(original, r_en.text)

    judge_in = (
        f"Precomputed judge_tools.py metrics (do not run shell commands):\n"
        f"{json.dumps(metrics)}\n\nORIGINAL:\n{original}\n\nFINAL:\n{r_en.text}"
    )
    r_judge = call_agy(prompts["judge"], judge_in, judge_model)
    verdict = parse_judge_json(r_judge.text)

    steps = (r_fr, r_he, r_en, r_judge)
    in_tok = sum(s.input_tokens for s in steps)
    out_tok = sum(s.output_tokens for s in steps)
    cost = round(sum(s.cost_usd for s in steps), 6)
    elapsed = round(time.perf_counter() - t0, 2)

    entry = {
        "text": text_path.stem, "noise": noise_type, "level": level, "seed": seed,
        "original": original, "noisy": noisy, "french": r_fr.text, "hebrew": r_he.text,
        "final_en": r_en.text, "metrics": metrics, "judge": verdict,
        "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": cost, "seconds": elapsed,
    }
    with _LOG_LOCK:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "text": text_path.stem, "noise": noise_type, "level": level,
        "cosine_sim": metrics["cosine_sim"], "levenshtein_sim": metrics["levenshtein_sim"],
        "judge_score": verdict.get("score", ""), "meaning_preserved": verdict.get("meaning_preserved", ""),
        "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": cost, "seconds": elapsed,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser(description="Run translation evaluation grid.")
    p.add_argument("--version", required=True, choices=("A", "B"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--translator-model", default="gemini-4-carbon-low")
    p.add_argument("--judge-model", default="gemini-4-neon-high")
    args = p.parse_args()

    find_agy()
    vdir = Path("versions") / args.version
    prompts = {
        "fr": (vdir / "translator-fr.md").read_text(encoding="utf-8"),
        "he": (vdir / "translator-he.md").read_text(encoding="utf-8"),
        "en": (vdir / "translator-en.md").read_text(encoding="utf-8"),
        "judge": (Path("versions") / "judge.md").read_text(encoding="utf-8"),
    }
    texts = sorted(Path("texts").glob("t*.txt"))
    jobs = [(tp, n, lvl) for tp in texts for n, lvl in CONDITIONS]

    log_path = Path("runs") / f"log-{args.version}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    compare_texts("warmup", "warmup")  # Pre-load embedding model once before threads start.

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(
                run_one, tp, n, lvl, args.seed, prompts,
                args.translator_model, args.judge_model, log_path,
            )
            for tp, n, lvl in jobs
        ]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"[done] {row['text']} {row['noise']}={row['level']} "
                f"cos={row['cosine_sim']:.3f} lev={row['levenshtein_sim']:.3f} "
                f"judge={row['judge_score']} ({row['seconds']}s)",
                flush=True,
            )

    order = {(tp.stem, n, lvl): i for i, (tp, n, lvl) in enumerate(jobs)}
    rows.sort(key=lambda r: order[(r["text"], r["noise"], r["level"])])

    out_csv = Path("results") / f"{args.version}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_csv} and log to {log_path}")


if __name__ == "__main__":
    main()
