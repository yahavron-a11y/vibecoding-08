# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "sentence-transformers",
#   "rapidfuzz",
# ]
# ///
"""Compute Levenshtein similarity and multilingual embedding cosine metrics."""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from rapidfuzz.distance import Levenshtein
from sentence_transformers import SentenceTransformer

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


@functools.lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def levenshtein_sim(a: str, b: str) -> float:
    """Return 1 - Levenshtein distance / max(len(a), len(b))."""
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - Levenshtein.distance(a, b) / max_len


def cosine_sim(a: str, b: str) -> float:
    """Return dot product of L2-normalized multilingual MiniLM embeddings."""
    embs = _get_model().encode(
        [a, b],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return float(embs[0] @ embs[1])


def cosine_dist(a: str, b: str) -> float:
    """Return 1 - cosine_sim(a, b)."""
    return 1.0 - cosine_sim(a, b)


def compare_texts(a: str, b: str) -> dict[str, float]:
    """Return levenshtein_sim, cosine_sim, and cosine_dist for a pair of texts."""
    lev = levenshtein_sim(a, b)
    cos = cosine_sim(a, b)
    return {
        "levenshtein_sim": round(lev, 6),
        "cosine_sim": round(cos, 6),
        "cosine_dist": round(1.0 - cos, 6),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Compare two UTF-8 text files with Levenshtein and cosine similarity."
    )
    parser.add_argument("file_a", type=Path, help="First UTF-8 text file")
    parser.add_argument("file_b", type=Path, help="Second UTF-8 text file")
    args = parser.parse_args()

    text_a = args.file_a.read_text(encoding="utf-8").strip()
    text_b = args.file_b.read_text(encoding="utf-8").strip()
    print(json.dumps(compare_texts(text_a, text_b), indent=2))


if __name__ == "__main__":
    main()
