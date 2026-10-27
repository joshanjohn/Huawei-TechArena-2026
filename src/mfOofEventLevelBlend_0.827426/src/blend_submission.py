"""Blend submission CSVs / FINAL holdout predictions by weighted logit average (weights validated on VA/VB).
Usage: python blend_submission.py --out E14_final --sub E11_final:0.6 --pred E13/holdout_pred_xgboost_FINAL.parquet:0.4"""
import argparse

import numpy as np
import polars as pl

from common import ARTIFACTS, INTERIM, ROOT
from predict import validate_submission


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sub", nargs="*", default=[], help="<exp dir>:<weight> of an existing submission.csv")
    ap.add_argument("--pred", nargs="*", default=[], help="<artifact parquet>:<weight> with event_idx,item,pred")
    a = ap.parse_args()
    order = pl.read_csv(ROOT / "example_submission.csv", columns=["rowid"], schema_overrides={"rowid": pl.String})
    rid = pl.read_parquet(INTERIM / "enc_cands.parquet", columns=["event_idx", "item", "rowid"])
    z, wsum = np.zeros(order.height), 0.0
    for spec in a.sub:
        name, w = spec.rsplit(":", 1)
        s = pl.read_csv(ARTIFACTS / name / "submission.csv", schema_overrides={"rowid": pl.String})
        z += float(w) * logit(order.join(s, on="rowid", how="left")["predicted_probability"].to_numpy()); wsum += float(w)
    for spec in a.pred:
        name, w = spec.rsplit(":", 1)
        p = pl.read_parquet(ARTIFACTS / name).join(rid, on=["event_idx", "item"]).select("rowid", "pred")
        z += float(w) * logit(order.join(p, on="rowid", how="left")["pred"].to_numpy()); wsum += float(w)
    out = ARTIFACTS / a.out
    out.mkdir(parents=True, exist_ok=True)
    order.with_columns(pl.Series("predicted_probability", 1 / (1 + np.exp(-z / wsum)))).write_csv(out / "submission.csv", float_precision=8)
    print(validate_submission(out / "submission.csv"))
