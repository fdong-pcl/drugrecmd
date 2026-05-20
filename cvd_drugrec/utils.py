from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable


def safe_list(value: Any) -> list[Any]:
    """Parse MIMIC-style list strings without executing arbitrary code."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, float) and value != value:
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return [text]
    if isinstance(parsed, list):
        return parsed
    return [parsed]


def normalize_token(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.replace("(liquid)", "").strip()
    return text


def dose_bucket(value: Any) -> str:
    try:
        dose = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return "unknown"
    if dose <= 0:
        return "unknown"
    if dose < 1:
        return "micro"
    if dose < 10:
        return "low"
    if dose < 100:
        return "medium"
    if dose < 1000:
        return "high"
    return "very_high"


def read_subject_split(path: Path) -> set[int]:
    subjects: set[int] = set()
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                subjects.add(int(line))
    return subjects


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def metric_at_threshold(scores: dict[str, float], threshold: float) -> list[str]:
    return [label for label, score in scores.items() if score >= threshold]
