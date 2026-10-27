"""Event-level blend that produced the 0.827426 leaderboard submission (BLEND4, b=0.3).

Keeps the base submission's within-event ordering exactly and replaces each event's mean logit by a mix of the base
event mean and the TA2 model's (standardised) event mean:
    z_row = base_row - base_event_mean + (1 - b) * base_event_mean + b * std_match(new_event_mean)

Usage:
  python blend_eventlevel.py --base <base submission.csv> --new ../artifacts/E14_final/submission.csv \
                             --b 0.3 --out ../artifacts/BLEND4_final/submission_eventlevel_b30.csv
"""
import argparse

import numpy as np
import polars as pl

from common import INTERIM, ROOT
from predict import validate_submission


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base submission (its within-event order is kept)")
    ap.add_argument("--new", required=True, help="submission whose event-level signal is mixed in")
    ap.add_argument("--b", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    order = pl.read_csv(ROOT / "example_submission.csv", columns=["rowid"], schema_overrides={"rowid": pl.String})
    load = lambda p: order.join(pl.read_csv(p, schema_overrides={"rowid": pl.String}), on="rowid", how="left")[
        "predicted_probability"].to_numpy()
    rid = pl.read_parquet(INTERIM / "enc_cands.parquet", columns=["event_idx", "rowid"])
    ev = order.join(rid, on="rowid", how="left")["event_idx"].to_numpy()
    o = np.argsort(ev, kind="stable")
    inv = np.empty_like(o)
    inv[o] = np.arange(len(o))
    base = logit(load(a.base))[o].reshape(-1, 10)
    new = logit(load(a.new))[o].reshape(-1, 10)
    mb, mn = base.mean(1, keepdims=True), new.mean(1, keepdims=True)
    mn = (mn - mn.mean()) / mn.std() * mb.std() + mb.mean()
    z = (base - mb + (1 - a.b) * mb + a.b * mn).ravel()[inv]
    order.with_columns(pl.Series("predicted_probability", 1 / (1 + np.exp(-z)))).write_csv(a.out, float_precision=8)
    print(validate_submission(a.out))
