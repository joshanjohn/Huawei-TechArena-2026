"""Append-only experiment registry: artifacts/experiments.jsonl (one JSON record per run)."""
import json
import time

from common import ARTIFACTS


def log_run(exp_id: str, record: dict):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rec = {"exp_id": exp_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
    with open(ARTIFACTS / "experiments.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec
