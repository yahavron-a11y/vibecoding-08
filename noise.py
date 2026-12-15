"""Inject deterministic character-level or word-level noise into text."""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
from pathlib import Path

_KEYBOARD_ROWS = (
    ("qwertyuiop", 0.0),
    ("asdfghjkl", 0.25),
    ("zxcvbnm", 0.75),
)

_UNRELATED_WORDS = (
    "banana", "spaceship", "violin", "umbrella", "penguin", "volcano",
    "teapot", "cactus", "submarine", "flamingo", "telescope", "pancake",
    "glacier", "harmonica", "hedgehog", "windmill", "compass", "avocado",
    "lantern", "dolphin", "pretzel", "carousel", "backpack", "kangaroo",
    "mushroom", "accordion", "waterfall", "pineapple", "trampoline",
    "squirrel", "marshmallow", "lighthouse", "chameleon", "snowflake",
    "boomerang", "cupcake", "giraffe", "meteor", "origami", "xylophone",
    "octopus", "tangerine", "hammock", "peacock", "kazoo", "igloo",
)


def _build_qwerty_neighbors() -> dict[str, str]:
    coords: dict[str, tuple[int, float]] = {}
    for row_idx, (keys, offset) in enumerate(_KEYBOARD_ROWS):
        for col_idx, ch in enumerate(keys):
            coords[ch] = (row_idx, col_idx + offset)
    neighbors: dict[str, str] = {}
    for ch, (r1, c1) in coords.items():
        adj = [
            other
            for other, (r2, c2) in coords.items()
            if other != ch and math.hypot(r1 - r2, c1 - c2) <= 1.35
        ]
        neighbors[ch] = "".join(adj)
    return neighbors


_QWERTY_NEIGHBORS = _build_qwerty_neighbors()
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z]+")


def _match_case(template: str, replacement: str) -> str:
    if template.isupper() and len(template) > 1:
        return replacement.upper()
    if template[0].isupper():
        return replacement.capitalize()
    return replacement


def char_noise(text: str, level: float, seed: int) -> str:
    """Apply replace/delete/swap noise to a fraction `level` of letters."""
    rng = random.Random(seed)
    frac = max(0.0, min(1.0, level))
    chars = list(text)
    letter_indices = [i for i, ch in enumerate(chars) if ch.lower() in _QWERTY_NEIGHBORS]
    count = round(len(letter_indices) * frac)
    chosen = sorted(rng.sample(letter_indices, count), reverse=True)

    for idx in chosen:
        if idx >= len(chars) or chars[idx].lower() not in _QWERTY_NEIGHBORS:
            continue
        ops = ["replace", "delete"]
        if idx + 1 < len(chars) and chars[idx + 1].isalpha():
            ops.append("swap")
        op = rng.choice(ops)
        if op == "replace":
            nbr = rng.choice(_QWERTY_NEIGHBORS[chars[idx].lower()])
            chars[idx] = nbr.upper() if chars[idx].isupper() else nbr
        elif op == "delete":
            chars.pop(idx)
        else:
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def word_noise(text: str, level: float, seed: int) -> str:
    """Replace a fraction `level` of words with unrelated English words."""
    rng = random.Random(seed)
    frac = max(0.0, min(1.0, level))
    tokens = _TOKEN_RE.findall(text)
    word_indices = [i for i, tok in enumerate(tokens) if tok[0].isalpha()]
    count = round(len(word_indices) * frac)
    chosen = rng.sample(word_indices, count)

    for idx in chosen:
        original = tokens[idx]
        replacement = rng.choice(_UNRELATED_WORDS)
        while replacement == original.lower():
            replacement = rng.choice(_UNRELATED_WORDS)
        tokens[idx] = _match_case(original, replacement)
    return "".join(tokens)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Add character or word noise to text.")
    parser.add_argument("file", type=Path, help="Input UTF-8 text file")
    parser.add_argument("--type", choices=("char", "word"), required=True, dest="noise_type")
    parser.add_argument("--level", type=float, default=0.2, help="Noise fraction (0.0-1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=Path, default=None, help="Optional UTF-8 output file")
    args = parser.parse_args()

    text = args.file.read_text(encoding="utf-8")
    fn = char_noise if args.noise_type == "char" else word_noise
    noisy = fn(text, args.level, args.seed)

    if args.output is not None:
        args.output.write_text(noisy, encoding="utf-8")
    else:
        sys.stdout.write(noisy)
        if not noisy.endswith("\n"):
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
