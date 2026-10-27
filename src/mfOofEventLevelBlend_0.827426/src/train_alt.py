"""Alternative GBDT learners (CatBoost / XGBoost) on the same features as a LightGBM config, for blending (E13).
Usage: python train_alt.py --exp E13 --config configs/lgbm_e10.yaml --learner catboost --splits VA"""
import argparse
import time

import numpy as np
import polars as pl
import yaml

from build_features import FEAT_DIR
from common import ARTIFACTS, ROOT, SEED
from tracking import log_run
from validation import event_metrics


def load(cfg, split):
    fsets = cfg["fset"] if isinstance(cfg["fset"], list) else [cfg["fset"]]
    d = pl.read_parquet(FEAT_DIR / f"{split}_{fsets[0]}.parquet")
    for fs in fsets[1:]:
        d = d.join(pl.read_parquet(FEAT_DIR / f"{split}_{fs}.parquet"), on=["event_idx", "item"], how="left")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--learner", choices=["catboost", "xgboost"], required=True)
    ap.add_argument("--splits", nargs="+", default=["VA"])
    ap.add_argument("--iters", type=int, default=1500)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    for split in a.splits:
        d = load(cfg, split)
        feats = [c for c in d.columns if c not in cfg["exclude"]]
        fit, hold = d.filter(pl.col("is_holdout") == 0), d.filter(pl.col("is_holdout") == 1)
        X, y = fit.select(feats).to_numpy().astype(np.float32), fit["clicked"].to_numpy()
        Xh = hold.select(feats).to_numpy().astype(np.float32)
        del d, fit
        t0 = time.time()
        if a.learner == "catboost":
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=a.iters, learning_rate=0.06, depth=8, l2_leaf_reg=3, loss_function="Logloss",
                                   thread_count=10, random_seed=SEED, verbose=250, border_count=128)
            m.fit(X, y)
            p = m.predict_proba(Xh)[:, 1]
        else:
            import xgboost as xgb
            dtr = xgb.DMatrix(X, label=y)
            m = xgb.train(dict(objective="binary:logistic", eta=0.05, max_depth=7, min_child_weight=50, subsample=0.8,
                               colsample_bytree=0.6, tree_method="hist", nthread=10, seed=SEED, eval_metric="auc"),
                          dtr, a.iters)
            p = m.predict(xgb.DMatrix(Xh))
        out = ARTIFACTS / a.exp
        out.mkdir(parents=True, exist_ok=True)
        if split != "FINAL":
            h = event_metrics(hold["event_idx"].to_numpy(), hold["clicked"].to_numpy(), p, n_boot=0)
            print(f"{a.exp} {a.learner} {split}: {h} time={time.time() - t0:.0f}s", flush=True)
            log_run(a.exp, {"split": split, "learner": a.learner, "config": cfg, "holdout": h, "runtime_s": round(time.time() - t0, 1)})
        hold.select("event_idx", "item", "clicked").with_columns(pl.Series("pred", p)) \
            .write_parquet(out / f"holdout_pred_{a.learner}_{split}.parquet")
