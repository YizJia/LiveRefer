"""Read questions without exposing references to prediction adapters."""

import json
from pathlib import Path

EXAMPLE = Path("examples/benchmark.json")
PREDICTIONS = Path("outputs/example.jsonl")


def questions(path):
    seen = set()
    for entry in json.loads(path.read_text(encoding="utf-8")):
        for q in sorted(entry["qa"], key=lambda x: x["query_frame_index"]):
            key = q["question_id"]
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError(f"Missing or duplicate question ID: {key!r}")
            seen.add(key)
            if q["question_type"] not in ("MCQ", "Description"):
                raise ValueError(f"Unknown question type for {key}")
            yield entry, q


def grounded(q):
    objects = q["target_objects"]
    return bool(objects) and all(
        obj.get("box") or obj.get("point") or obj.get("mask")
        for obj in objects.values()
    )
