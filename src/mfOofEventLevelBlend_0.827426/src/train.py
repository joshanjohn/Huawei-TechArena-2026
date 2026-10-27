"""Train + evaluate a GBDT config on one or more splits.

Protocol per split:
  1. inner fit on fit rows with ts < C - 1 day, early stopping on the last day before C;
  2. refit on all fit rows with round(best_iter * refit_round_scale) rounds;
  3. score the holdout (first event per user after C) and log metrics.
Usage: python train.py --exp E1 --config configs/lgbm_e1.yaml --splits VA VB
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
import polars as pl
import yaml

from build_features import FEAT_DIR
from common import ARTIFACTS, DAY, ROOT, SEED
from tracking import log_run
from validation import SPLITS, T0, event_metrics


def run_split(cfg, split, exp):
    fsets = cfg["fset"] if isinstance(cfg["fset"], list) else [cfg["fset"]]
    d = pl.read_parquet(FEAT_DIR / f"{split}_{fsets[0]}.parquet")
    for fs in fsets[1:]:
        d = d.join(pl.read_parquet(FEAT_DIR / f"{split}_{fs}.parquet"), on=["event_idx", "item"], how="left")
    C = SPLITS[split]
    if cfg.get("cf_days_feature"):   # days of click data behind the rolling CF factors (fit rows: their day; holdout: C)
        d = d.with_columns(((pl.min_horizontal(pl.col("ts"), pl.lit(C)) - T0) // DAY).alias("cf_days"))
    if cfg.get("min_fit_days_before_c"):   # keep only fit rows from the last k days before C
        d = d.filter((pl.col("is_holdout") == 1) | (pl.col("ts") >= C - cfg["min_fit_days_before_c"] * DAY))
    feats = [c for c in d.columns if c not in cfg["exclude"]]
    fit, hold = d.filter(pl.col("is_holdout") == 0), d.filter(pl.col("is_holdout") == 1)
    inner_tr, inner_es = fit.filter(pl.col("ts") < C - DAY), fit.filter(pl.col("ts") >= C - DAY)
    params = {**cfg["params"], "seed": SEED}
    t0 = time.time()
    ds = lambda f: lgb.Dataset(f.select(feats).to_numpy().astype(np.float32), f["clicked"].to_numpy(), feature_name=feats, free_raw_data=True)
    m1 = lgb.train(params, ds(inner_tr), cfg["num_boost_round"], valid_sets=[ds(inner_es)],
                   callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False), lgb.log_evaluation(200)])
    best = cfg.get("fixed_rounds") or m1.best_iteration
    n_refit = int(round(best * cfg["refit_round_scale"]))
    m2 = lgb.train(params, ds(fit), n_refit)
    Xh = hold.select(feats).to_numpy().astype(np.float32)
    y, e = hold["clicked"].to_numpy(), hold["event_idx"].to_numpy()
    res = {"inner_es_auc": float(m1.best_score["valid_0"]["auc"]) if "auc" in m1.best_score["valid_0"] else None,
           "best_iter": best, "refit_rounds": n_refit,
           "holdout_inner_model": event_metrics(e, y, m1.predict(Xh, num_iteration=best), n_boot=0),
           "holdout": event_metrics(e, y, m2.predict(Xh)), "runtime_s": round(time.time() - t0, 1),
           "n_fit_rows": fit.height, "n_holdout_rows": hold.height}
    imp = sorted(zip(feats, m2.feature_importance("gain")), key=lambda t: -t[1])
    res["top_gain"] = [(f, round(g / sum(x for _, x in imp), 4)) for f, g in imp[:15]]
    out = ARTIFACTS / exp
    out.mkdir(parents=True, exist_ok=True)
    m2.save_model(str(out / f"model_{split}.txt"))
    hold.select("event_idx", "item", "clicked").with_columns(pl.Series("pred", m2.predict(Xh))).write_parquet(out / f"holdout_pred_{split}.parquet")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", nargs="+", default=["VA", "VB"])
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    cfg["params"].setdefault("metric", "auc")
    for s in a.splits:
        r = run_split(cfg, s, a.exp)
        h = r["holdout"]
        print(f"{a.exp} {s}: AUC={h['auc']:.4f} CI={h['auc_ci95'][0]:.4f}-{h['auc_ci95'][1]:.4f} "
              f"event={h['event_auc']:.4f} within={h['within_auc']:.4f} | inner-model AUC={r['holdout_inner_model']['auc']:.4f} "
              f"best_iter={r['best_iter']} time={r['runtime_s']}s")
        print("  top gain:", r["top_gain"][:10])
        log_run(a.exp, {"split": s, "config": cfg, **r})
