"""Thin wrapper for isolated non-interactive `agy` CLI calls."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class AgyResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float
    conversation_id: str = ""


def find_agy() -> str:
    exe = shutil.which("agy")
    if not exe:
        raise FileNotFoundError("`agy` CLI not found on PATH.")
    return exe


def call_agy(
    instructions: str,
    user_content: str,
    model: str,
    timeout: int = 180,
    retries: int = 2,
) -> AgyResult:
    """Run a single isolated non-interactive `agy -p` turn and parse JSON output."""
    exe = find_agy()
    prompt = f"{instructions.strip()}\n\n{user_content.strip()}"
    cmd = [
        exe,
        "--output-format",
        "json",
        "--disable-slash-commands",
        "--model",
        model,
        "-p",
        prompt,
    ]
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
            )
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"agy exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}"
                )
            data = _extract_json_object(proc.stdout)
            usage = data.get("usage") or {}
            return AgyResult(
                text=str(data.get("response", "")).strip(),
                input_tokens=int(usage.get("input_tokens", 0) or 0),
                output_tokens=int(usage.get("output_tokens", 0) or 0),
                cost_usd=float(data.get("cost_usd", usage.get("cost_usd", 0.0)) or 0.0),
                seconds=float(data.get("duration_seconds", elapsed) or elapsed),
                conversation_id=str(data.get("conversation_id", "")),
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"agy call failed after {retries + 1} attempts: {last_err}") from last_err


def _extract_json_object(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in output: {raw[:200]!r}")
    return json.loads(s[start : end + 1])


def parse_judge_json(raw: str) -> dict[str, Any]:
    """Parse JSON returned by the QA judge, tolerating markdown code fences."""
    return _extract_json_object(raw)
