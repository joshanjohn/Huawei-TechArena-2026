"""Out-of-fold MF features (E15).

World = all labelled events before the cutoff C. Events are split into K folds by a hash of event_idx. For fold k the MF
(mf.py, E8 settings) is trained on the other folds' events plus impression-less clicks, with fold k's own clicks removed
from the click log (they would otherwise leak back through later events' history lists). Fold-k events are scored by
that model, so every training row gets MF features from a model trained on (K-1)/K of the full data, i.e. the same
data regime as the model that scores the holdout / evaluation events (trained on all labelled events before C).
Taste is static (no drift), so using a user's later events for an earlier event's features is statistically harmless;
the holdout itself stays strictly point-in-time.

Usage: python oof.py VB [FINAL]   -> data/features/<split>_oof.parquet
"""
import sys

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

import cf_features as cff
from common import INTERIM, Timer
from features import click_log
from mf import fit_mf, mf_scores
from validation import make_split

K = 5
MF_CFG = dict(lam=1.0, lr=0.005, epochs=10, max_norm=2.5)
BASES = {"g16": 16, "g20": 20}
SEEDS = [0]


def fold_of(event_idx):
    return (event_idx.astype(np.int64) * 2654435761 % 1000003) % K


def train_mf(a, rows, clog, nU, nI, base, seed):
    """SVD init (global components) on `clog`, then MF on events `rows` + clicks in clog not among rows' labels."""
    cff.configure(variants=[(base, "glob", BASES[base], 2)])
    V0, wi, _ = cff.fit_item_factors(clog, nU, nI)[base]
    ui = clog.select("user", "item").unique()
    M = sp.csr_matrix((np.ones(ui.height), (ui["user"].to_numpy(), ui["item"].to_numpy())), shape=(nU, nI))
    du, di = np.asarray(M.sum(1)).ravel(), np.asarray(M.sum(0)).ravel()
    U0 = np.asarray((sp.diags(1 / np.sqrt(du + 1e-9)) @ M @ sp.diags(wi)) @ V0)
    U0 = U0 / np.abs(U0[du > 0]).mean() * 0.5
    V0 = V0 / np.abs(V0[di > 0]).mean() * 0.5
    y = a["clicked"][rows]
    ch = y.max(1) == 1
    labc = pl.DataFrame({"user": a["user"][rows][ch], "item": a["items"][rows][ch, y[ch].argmax(1)], "ts": a["ts"][rows][ch]})
    extra = clog.select("user", "item", "ts").join(labc.with_columns(pl.col("user").cast(clog["user"].dtype),
                                                                     pl.col("item").cast(clog["item"].dtype),
                                                                     pl.col("ts").cast(clog["ts"].dtype)),
                                                   on=["user", "item", "ts"], how="anti")
    neg_p = np.bincount(a["items"][rows].ravel(), minlength=nI).astype(np.float64)
    P, _ = fit_mf(nU, nI, a["user"][rows], a["items"][rows], np.where(ch, y.argmax(1) + 1, 0),
                  extra["user"].to_numpy(), extra["item"].to_numpy(), D=V0.shape[1], U0=U0, V0=V0, seed=seed,
                  neg_p=neg_p, verbose=False, **MF_CFG)
    return P


def mf_feats(P, a, rows, imp_rows, nU):
    p, s, pany = mf_scores(P, a["user"][rows], a["items"][rows])
    U, V = P["U"].numpy(), P["V"].numpy()
    # history cosine: candidate vs mean (normalised) vector of the event's own history items
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    H = a["hist"][rows]
    hm = H < V.shape[0]
    hv = (Vn[np.where(hm, H, 0)] * hm[..., None]).sum(1)
    hv /= np.linalg.norm(hv, axis=1, keepdims=True) + 1e-9
    cos = np.where(hm.any(1)[:, None], np.einsum("ecd,ed->ec", Vn[a["items"][rows]], hv), -2)
    imp = cff._imp_score(a, imp_rows, rows, V, nU)
    return dict(mf_p=p, mf_s=s, mf_pany=np.repeat(pany[:, None], 10, 1), mf_imp=imp, mf_hcos=cos,
                mf_null=np.repeat((P["au"].numpy()[a["user"][rows]] + P["c0"].item())[:, None], 10, 1),
                mf_ib=P["bi"].numpy()[a["items"][rows]], mf_vnorm=np.linalg.norm(V[a["items"][rows]], axis=2),
                mf_unorm=np.repeat(np.linalg.norm(U[a["user"][rows]], axis=1)[:, None], 10, 1))


def build(split):
    torch.set_num_threads(10)
    ev = pl.read_parquet(INTERIM / "enc_events.parquet")
    ca = pl.read_parquet(INTERIM / "enc_cands.parquet", columns=["event_idx", "item", "clicked"])
    a = dict(np.load(INTERIM / "arrays.npz"))
    nU, nI = int(a["n_users"]), int(a["n_items"])
    spl = make_split(ev, split)
    C, hold = spl.cutoff, np.sort(spl.holdout_events.to_numpy())
    lab_ev = ev.filter(~pl.col("is_eval") & (pl.col("ts") < C)).select("event_idx", "user", "ts")
    lab = ca.join(lab_ev, on="event_idx").with_columns(pl.col("clicked").cast(pl.Int32).alias("c"))
    known_ev = ev.filter((pl.col("ts") < C) | pl.col("event_idx").is_in(spl.holdout_events.implode()))
    clog = click_log(known_ev, lab).filter(pl.col("ts") < C)
    world = np.sort(lab_ev["event_idx"].to_numpy())
    fo = fold_of(world)
    nb = len(BASES) * len(SEEDS)
    parts = []
    for k in list(range(K)) + ["ref"]:
        if k == "ref":
            tr_rows, q_rows, cl = world, hold, clog
        else:
            tr_rows, q_rows = world[fo != k], world[fo == k]
            y = a["clicked"][q_rows]
            ch = y.max(1) == 1
            drop = pl.DataFrame({"user": a["user"][q_rows][ch], "item": a["items"][q_rows][ch, y[ch].argmax(1)],
                                 "ts": a["ts"][q_rows][ch]})
            drop = drop.with_columns([pl.col(c).cast(clog[c].dtype) for c in ("user", "item", "ts")])
            cl = clog.join(drop, on=["user", "item", "ts"], how="anti")
        with Timer(f"oof {split} fold={k} train={len(tr_rows)} score={len(q_rows)} clicks={cl.height}"):
            acc = None
            for base in BASES:
                for seed in SEEDS:
                    P = train_mf(a, tr_rows, cl, nU, nI, base, seed)
                    f = mf_feats(P, a, q_rows, tr_rows, nU)
                    acc = f if acc is None else {kk: acc[kk] + f[kk] for kk in acc}
            acc = {kk: v / nb for kk, v in acc.items()}
            parts.append(pl.DataFrame({"event_idx": np.repeat(q_rows, 10).astype(np.int32),
                                       "item": a["items"][q_rows].ravel(),
                                       **{kk: v.ravel().astype(np.float32) for kk, v in acc.items()}}))
    df = pl.concat(parts)
    return cff.event_relative(df, ["mf_s", "mf_imp", "mf_hcos"])


if __name__ == "__main__":
    from build_features import FEAT_DIR
    for s in sys.argv[1:]:
        df = build(s)
        df.write_parquet(FEAT_DIR / f"{s}_oof.parquet")
        print(s, df.shape, flush=True)
