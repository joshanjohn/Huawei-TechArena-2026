"""E0: harness check with trivial single-signal scorers on the holdout of each split (no model fitting)."""
import numpy as np
import polars as pl

from build_features import FEAT_DIR
from tracking import log_run
from validation import event_metrics


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


SCORERS = {
    "random": lambda d, rng: rng.random(d.height),
    "item_ctr": lambda d, rng: d["i_ctr"].to_numpy(),
    "user_rate": lambda d, rng: d["u_rate"].to_numpy(),
    "in_history": lambda d, rng: d["uih_cnt"].to_numpy() + 1e-3 * rng.random(d.height),
    "prior_impr": lambda d, rng: d["ui_n"].to_numpy() + 1e-3 * rng.random(d.height),
    "naive_combo": lambda d, rng: logit(d["i_ctr"].to_numpy()) + logit(d["u_rate"].to_numpy())
                                  + 1.5 * (d["uih_cnt"].to_numpy() > 0) + 0.8 * np.minimum(d["ui_n"].to_numpy(), 3),
}

if __name__ == "__main__":
    for split in ("VA", "VB"):
        d = pl.read_parquet(FEAT_DIR / f"{split}_base.parquet").filter(pl.col("is_holdout") == 1)
        y, e = d["clicked"].to_numpy(), d["event_idx"].to_numpy()
        for name, f in SCORERS.items():
            m = event_metrics(e, y, f(d, np.random.default_rng(0)), n_boot=50)
            print(f"{split} {name:12s} auc={m['auc']:.4f} ci={m['auc_ci95'][0]:.4f}-{m['auc_ci95'][1]:.4f} "
                  f"event_auc={m['event_auc']:.4f} within={m['within_auc']:.4f}")
            log_run(f"E0_{name}", {"split": split, "metrics": m})
