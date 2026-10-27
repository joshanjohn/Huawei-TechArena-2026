"""Final training on all labelled data (split FINAL) and submission generation.

Rounds: inner early stopping on the last train day (fit on earlier days), then refit on all fit rows with
round(best_iter * refit_round_scale) rounds, or a fixed --rounds override. Writes artifacts/<exp>/submission.csv
and validates it against evaluation.csv.
"""
import argparse
import hashlib

import lightgbm as lgb
import numpy as np
import polars as pl
import yaml

from build_features import FEAT_DIR
from common import ARTIFACTS, DAY, INTERIM, ROOT, SEED
from validation import SPLITS


def load(cfg):
    fsets = cfg["fset"] if isinstance(cfg["fset"], list) else [cfg["fset"]]
    d = pl.read_parquet(FEAT_DIR / f"FINAL_{fsets[0]}.parquet")
    for fs in fsets[1:]:
        d = d.join(pl.read_parquet(FEAT_DIR / f"FINAL_{fs}.parquet"), on=["event_idx", "item"], how="left")
    return d


def validate_submission(path):
    sub = pl.read_csv(path, schema_overrides={"rowid": pl.String})
    ev = pl.read_csv(ROOT / "example_submission.csv", columns=["rowid"], schema_overrides={"rowid": pl.String})
    assert sub.columns == ["rowid", "predicted_probability"], sub.columns
    assert sub.height == ev.height == 529390, (sub.height, ev.height)
    assert sub["rowid"].n_unique() == sub.height
    assert sub.join(ev, on="rowid", how="anti").height == 0 and ev.join(sub, on="rowid", how="anti").height == 0
    p = sub["predicted_probability"]
    assert p.null_count() == 0 and p.is_finite().all() and p.min() >= 0 and p.max() <= 1
    return {"rows": sub.height, "min": p.min(), "max": p.max(), "mean": p.mean(),
            "md5": hashlib.md5(open(path, "rb").read()).hexdigest()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--blend_mf", type=float, default=0.0, help="weight of logit(mf_p) blended into the GBDT logit")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    params = {**cfg["params"], "seed": SEED, "metric": "auc"}
    d = load(cfg)
    feats = [c for c in d.columns if c not in cfg["exclude"]]
    fit, ev_rows = d.filter(pl.col("is_holdout") == 0), d.filter(pl.col("is_holdout") == 1)
    del d
    ds = lambda f: lgb.Dataset(f.select(feats).to_numpy().astype(np.float32), f["clicked"].to_numpy(), feature_name=feats)
    C = SPLITS["FINAL"]
    if a.rounds is None:
        m1 = lgb.train(params, ds(fit.filter(pl.col("ts") < C - DAY)), cfg["num_boost_round"],
                       valid_sets=[ds(fit.filter(pl.col("ts") >= C - DAY))],
                       callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False), lgb.log_evaluation(200)])
        rounds = int(round(m1.best_iteration * cfg["refit_round_scale"]))
        print("inner best_iter", m1.best_iteration, "inner auc", m1.best_score["valid_0"]["auc"])
    else:
        rounds = a.rounds
    m = lgb.train(params, ds(fit), rounds)
    out = ARTIFACTS / a.exp
    out.mkdir(parents=True, exist_ok=True)
    m.save_model(str(out / "model_FINAL.txt"))
    pred = m.predict(ev_rows.select(feats).to_numpy().astype(np.float32))
    if a.blend_mf:   # validated on VA/VB/VC: w=0.2 gives +0.0005 AUC
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        z = (1 - a.blend_mf) * lg(pred) + a.blend_mf * lg(ev_rows["mf_p"].to_numpy())
        pred = 1 / (1 + np.exp(-z))
    rid = pl.read_parquet(INTERIM / "enc_cands.parquet", columns=["event_idx", "item", "rowid"])
    sub = (ev_rows.select("event_idx", "item").with_columns(pl.Series("predicted_probability", pred))
                  .join(rid, on=["event_idx", "item"]).select("rowid", "predicted_probability"))
    order = pl.read_csv(ROOT / "example_submission.csv", columns=["rowid"], schema_overrides={"rowid": pl.String})
    sub = order.join(sub, on="rowid", how="left")
    path = out / "submission.csv"
    sub.write_csv(path, float_precision=8)
    print("rounds", rounds, "submission check:", validate_submission(path))
