"""Dedicated event-level model (E17): P(any click in the event) from event aggregates of the row features.

Global AUC rewards ranking whole events by their click propensity (one event per user in the evaluation set). The row
GBDT only learns that as a by-product; this model targets it directly. Features: the event's first-row user/context
features plus max / mean / std / logsumexp of the main candidate scores, and the row GBDT's summed prediction (from the
same split's E16 run, holdout only, so it is not used as a training feature).

Usage: python event_model.py --split VB [--fsets base cf6 oofp]  -> prints event AUC, saves artifacts/E17/event_<split>.parquet
"""
import argparse

import lightgbm as lgb
import numpy as np
import polars as pl

from build_features import FEAT_DIR
from common import ARTIFACTS, DAY, SEED
from validation import SPLITS
from sklearn.metrics import roc_auc_score

USER_COLS = ["u_ev", "u_evc", "u_ev_24h", "u_evc_24h", "u_rate", "u_since_last_ev", "h_len", "h_since_last", "h_span",
             "h_nuniq", "h_cnt24h", "hour", "n_clicks_known", "mf_pany", "mf_null", "mf_unorm", "o_mf_pany",
             "o_mf_null", "o_mf_unorm", "ref_pany"]
SCORE_COLS = ["mf_p", "mf_s", "o_mf_p", "o_mf_s", "o_mf_hcos", "mf_imp", "ref_p", "g16", "g28", "rsvd16", "i_ctr",
              "uih_cnt", "ui_c", "o_mf_ib"]


def event_frame(split, fsets):
    d = pl.read_parquet(FEAT_DIR / f"{split}_{fsets[0]}.parquet")
    for fs in fsets[1:]:
        d = d.join(pl.read_parquet(FEAT_DIR / f"{split}_{fs}.parquet"), on=["event_idx", "item"], how="left")
    users = [c for c in USER_COLS if c in d.columns]
    scores = [c for c in SCORE_COLS if c in d.columns]
    agg = [pl.col("clicked").max().alias("y"), pl.col("ts").first(), pl.col("is_holdout").first()]
    agg += [pl.col(c).first().alias(c) for c in users]
    for c in scores:
        agg += [pl.col(c).max().alias(f"{c}_max"), pl.col(c).mean().alias(f"{c}_mean"), pl.col(c).std().alias(f"{c}_std")]
    for c in [c for c in ("mf_s", "o_mf_s") if c in d.columns]:
        agg.append(pl.col(c).exp().sum().log().alias(f"{c}_lse"))
    for c in [c for c in ("mf_p", "o_mf_p", "ref_p") if c in d.columns]:
        agg.append(pl.col(c).sum().alias(f"{c}_sum"))
    return d.group_by("event_idx").agg(agg).sort("event_idx")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--fsets", nargs="+", default=["base", "cf6", "oofp"])
    ap.add_argument("--rounds", type=int, default=0)
    a = ap.parse_args()
    e = event_frame(a.split, a.fsets)
    feats = [c for c in e.columns if c not in ("event_idx", "y", "ts", "is_holdout")]
    fit, hold = e.filter(pl.col("is_holdout") == 0), e.filter(pl.col("is_holdout") == 1)
    C = SPLITS[a.split]
    prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.7,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=10, seed=SEED, metric="auc")
    X = lambda f: f.select(feats).to_numpy().astype(np.float32)
    if a.rounds:
        rounds = a.rounds
    else:
        itr, ies = fit.filter(pl.col("ts") < C - DAY), fit.filter(pl.col("ts") >= C - DAY)
        m1 = lgb.train(prm, lgb.Dataset(X(itr), itr["y"].to_numpy()), 3000, valid_sets=[lgb.Dataset(X(ies), ies["y"].to_numpy())],
                       callbacks=[lgb.early_stopping(150, verbose=False)])
        rounds = int(m1.best_iteration * 1.1)
        print("inner event AUC", round(m1.best_score["valid_0"]["auc"], 4), "rounds", rounds)
    m = lgb.train(prm, lgb.Dataset(X(fit), fit["y"].to_numpy()), rounds)
    p = m.predict(X(hold))
    out = ARTIFACTS / "E17"
    out.mkdir(parents=True, exist_ok=True)
    hold.select("event_idx", "y").with_columns(pl.Series("p_event", p)).write_parquet(out / f"event_{a.split}.parquet")
    if a.split != "FINAL":
        print(f"{a.split} event-model AUC {roc_auc_score(hold['y'], p):.4f}")
        for c in ["mf_p_sum", "o_mf_p_sum", "o_mf_pany", "mf_pany"]:
            if c in hold.columns:
                print(f"  baseline {c}: {roc_auc_score(hold['y'], hold[c].fill_null(0)):.4f}")
        imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda t: -t[1])[:12]
        print("  top:", [(f, round(g / sum(x for _, x in imp), 3)) for f, g in imp])
