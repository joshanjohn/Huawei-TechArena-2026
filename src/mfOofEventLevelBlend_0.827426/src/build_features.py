"""Build and cache a feature table for a split: data/features/<split>_<fset>.parquet

Usage: python build_features.py VA [VB FINAL] [--fset base] [--check-leak]
--check-leak rebuilds holdout features with every post-cutoff event removed (holdout events kept, labels hidden)
and asserts the holdout features are unchanged.
"""
import argparse

import polars as pl

from common import ROOT, Timer
from features import build_base, load
from validation import make_split

BUILDERS = {"base": build_base}
FEAT_DIR = ROOT / "data" / "features"


def build(name, fset="base", check_leak=False):
    ev, ca = load()
    sp = make_split(ev, name)
    print(f"{name}: cutoff={sp.cutoff} fit_events={len(sp.fit_events):,} holdout_events={len(sp.holdout_events):,}")
    with Timer(f"build {name}/{fset}"):
        df = BUILDERS[fset](sp, ev, ca)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(FEAT_DIR / f"{name}_{fset}.parquet")
    print(df.shape)
    if check_leak and name != "FINAL":
        keep = pl.concat([ev.filter(pl.col("ts") < sp.cutoff)["event_idx"], sp.holdout_events])
        ev2 = ev.join(keep.to_frame(), on="event_idx")
        ca2 = ca.join(keep.to_frame(), on="event_idx").with_columns(
            pl.when(pl.col("event_idx").is_in(sp.holdout_events.implode())).then(None).otherwise(pl.col("clicked")).alias("clicked"))
        with Timer("leak check rebuild"):
            df2 = BUILDERS[fset](sp, ev2, ca2)
        a = df.filter(pl.col("is_holdout") == 1).drop("clicked")
        b = df2.filter(pl.col("is_holdout") == 1).drop("clicked")
        assert a.shape == b.shape, (a.shape, b.shape)
        diffs = {c: int((a[c].fill_null(-1) != b[c].fill_null(-1)).sum()) for c in a.columns}
        bad = {c: v for c, v in diffs.items() if v}
        print("LEAK CHECK:", "PASS" if not bad else f"FAIL {bad}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--fset", default="base")
    ap.add_argument("--check-leak", action="store_true")
    a = ap.parse_args()
    for s in a.splits:
        build(s, a.fset, a.check_leak)
