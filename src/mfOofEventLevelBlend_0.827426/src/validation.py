"""Time-based validation splits and metrics.

A split is defined by a cutoff C:
  * labelled history: train events with ts < C (labels usable for statistics and model fitting)
  * fit rows:         train events with burn_in_start <= ts < C (point-in-time features)
  * holdout rows:     the FIRST train event of each user with ts >= C (mirrors the official evaluation)
The final "split" uses C = official cutoff and the evaluation events as holdout.
"""
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from common import CFG, DAY

T0 = CFG["train_start_ts"]
CUTOFF = CFG["cutoff_ts"]
SPLITS = {
    "VA": T0 + 4 * DAY,   # 2025-01-24 00:00 UTC
    "VB": T0 + 5 * DAY,   # 2025-01-25 00:00 UTC
    "VC": T0 + 6 * DAY,   # 2025-01-26 00:00 UTC (closest replica of the eval setup; 1 day of holdout)
    "FINAL": CUTOFF,
}


@dataclass
class Split:
    name: str
    cutoff: int
    fit_events: pl.Series      # event_idx used as model-fitting rows
    holdout_events: pl.Series  # event_idx scored for validation / submission


def make_split(events: pl.DataFrame, name: str, burn_in_days: int = 1) -> Split:
    c = SPLITS[name]
    tr = events.filter(~pl.col("is_eval"))
    fit = tr.filter((pl.col("ts") >= T0 + burn_in_days * DAY) & (pl.col("ts") < c))["event_idx"]
    if name == "FINAL":
        hold = events.filter(pl.col("is_eval"))["event_idx"]
    else:
        hold = (tr.filter(pl.col("ts") >= c).sort("ts", "event_idx")
                  .group_by("user", maintain_order=True).first()["event_idx"])
    return Split(name, c, fit, hold)


def event_metrics(event_idx: np.ndarray, y: np.ndarray, p: np.ndarray, n_boot: int = 200, seed: int = 0) -> dict:
    """Global AUC (+ bootstrap CI over events), event-level AUC (any click vs summed prob), within-event AUC."""
    df = pl.DataFrame({"e": event_idx, "y": y.astype(np.int8), "p": p})
    out = {"auc": float(roc_auc_score(y, p))}
    ev = df.group_by("e").agg(pl.col("y").max().alias("y"), pl.col("p").sum().alias("s"))
    out["event_auc"] = float(roc_auc_score(ev["y"], ev["s"]))
    # within-event: share of the event's negatives ranked below the clicked row (ties count half)
    pos = df.filter(pl.col("y") == 1).select("e", pl.col("p").alias("pp"))
    w = df.filter(pl.col("y") == 0).join(pos, on="e").group_by("e").agg(
        ((pl.col("p") < pl.col("pp")).cast(pl.Float64) + 0.5 * (pl.col("p") == pl.col("pp")).cast(pl.Float64)).mean().alias("a"))
    out["within_auc"] = float(w["a"].mean())
    if n_boot:
        # every event has exactly 10 rows, so events can be resampled as rows of a (n_events, 10) matrix
        s = df.sort("e")
        Y, P = s["y"].to_numpy().reshape(-1, 10), s["p"].to_numpy().reshape(-1, 10)
        rng = np.random.default_rng(seed)
        aucs = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(Y), len(Y))
            aucs.append(roc_auc_score(Y[pick].ravel(), P[pick].ravel()))
        out["auc_ci95"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    return out
