"""Shared paths, config and small helpers."""
import json
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
INTERIM = ROOT / CFG["interim_dir"]
ARTIFACTS = ROOT / CFG["artifacts_dir"]
SEED = CFG["seed"]
DAY = 86400


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self.t
        print(f"[{self.label}] {self.elapsed:.1f}s", flush=True)


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
