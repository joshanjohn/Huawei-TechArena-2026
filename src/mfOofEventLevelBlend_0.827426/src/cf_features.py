"""Point-in-time collaborative-filtering features (E3b).

Rolling scheme for a split with cutoff C:
  * fit-row events on day d (d = burn-in day .. C-1): item factors are fit on clicks known before day-start d;
  * holdout events: item factors fit on clicks known before C.
User side is a fold-in: the user's full click set strictly before the event timestamp, weighted like the fitted
matrix, projected on the item factors:  score(u,i,t) = (x_u(t) V) . V_i.
"""
import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from common import DAY, INTERIM, Timer
from features import click_log
from mf import fit_mf, mf_scores
from refine import refine, score
from validation import T0, make_split

# Variants: ("sym", k, tau) = symmetric-normalised SVD with degree regulariser tau (x mean degree, None = 0), top-k
#           ("glob", N, mindeg) = SVD fitted on users/items with >= mindeg clicks, keep the first N *global*
#                                 components (user participation > 0.2, trivial first one skipped)
VARIANTS = [("svd96", "sym", 96, None), ("rsvd16", "sym", 16, 1.0), ("t01k16", "sym", 16, 0.1),
            ("g16", "glob", 16, 2), ("g20", "glob", 20, 2), ("g28", "glob", 28, 2)]
REFINE_BASES = {"g16": "ref"}
MF = None   # full-likelihood MF (mf.py) settings, e.g. dict(base="g16", lam=1, lr=0.005, epochs=16, seeds=[0])   # factors refined with the choice likelihood (refine.py) -> <prefix>_p / _s / _pany


def configure(variants=None, refine_bases=None, mf=None):
    """Override the variant list / refined bases / MF settings (used by experiments after E5)."""
    global VARIANTS, REFINE_BASES, MF
    if mf is not None:
        MF = mf
    if variants is not None:
        VARIANTS = variants
    if refine_bases is not None:
        REFINE_BASES = refine_bases


CF_SETS = {
    # E6: refined rank-28 factors + rank-40 global SVD in addition to the E5 set
    "2": dict(variants=VARIANTS + [("g40", "glob", 40, 2)], refine_bases={"g16": "ref", "g28": "ref28"}),
    # E7: E5 set + full-likelihood MF trained on labelled events and extra history clicks
    "3": dict(mf=dict(base="g16", lam=1.0, lr=0.005, epochs=16, seeds=[0])),
    # E8: MF with impression-frequency negatives for the extra clicks and a row-norm cap
    "4": dict(mf=dict(base="g16", lam=1.0, lr=0.005, epochs=10, seeds=[0, 1], popneg=True, max_norm=2.5)),
    # E9: + impression fold-in (mean MF item vector over the user's past candidates) scored against each candidate
    "5": dict(mf=dict(base="g16", lam=1.0, lr=0.005, epochs=10, seeds=[0, 1], popneg=True, max_norm=2.5, imp=True)),
    # E10: MF averaged over ranks 16 and 20 (2 seeds each)
    # E12: + per-dimension MF utility terms u_k*v_k in a common ICA basis (fixed by the earliest fit group)
    "7": dict(mf=dict(base=["g16", "g20"], lam=1.0, lr=0.005, epochs=10, seeds=[0, 1], popneg=True, max_norm=2.5, imp=True,
                      dims=True)),
    "6": dict(mf=dict(base=["g16", "g20"], lam=1.0, lr=0.005, epochs=10, seeds=[0, 1], popneg=True, max_norm=2.5, imp=True)),
}


def _svd(X, k):
    U, s, Vt = svds(X, k=k, random_state=0)
    o = np.argsort(-s)
    return U[:, o], s[o], Vt[o]


def fit_item_factors(clicks: pl.DataFrame, nU: int, nI: int):
    ui = clicks.select("user", "item").unique()
    M = sp.csr_matrix((np.ones(ui.height), (ui["user"].to_numpy(), ui["item"].to_numpy())), shape=(nU, nI))
    du, di = np.asarray(M.sum(1)).ravel(), np.asarray(M.sum(0)).ravel()
    out, cache = {}, {}
    for name, kind, k, p in VARIANTS:
        if kind == "sym":
            tu, ti = (0.0, 0.0) if p is None else (p * du.mean(), p * di.mean())
            key = ("sym", p)
            kmax = max(kk for _, kd, kk, pp in VARIANTS if kd == "sym" and pp == p)
            wi = (di > 0) / np.sqrt(np.maximum(di + ti, 1e-9))
            if key not in cache:
                X = sp.diags(1 / np.sqrt(np.maximum(du + tu, 1e-9))) @ M @ sp.diags(wi)
                cache[key] = _svd(X, kmax)
            _, _, Vt = cache[key]
            out[name] = (Vt[:k].T.astype(np.float32), wi.astype(np.float32), tu)
        else:
            key = ("glob", p)
            keepu, keepi = du >= p, di >= p
            Mf = sp.diags(keepu.astype(float)) @ M @ sp.diags(keepi.astype(float))
            du2, di2 = np.asarray(Mf.sum(1)).ravel(), np.asarray(Mf.sum(0)).ravel()
            wi = keepi / np.sqrt(np.maximum(di2, 1))
            if key not in cache:
                X = sp.diags(1 / np.sqrt(np.maximum(du2, 1))) @ Mf @ sp.diags(wi)
                cache[key] = _svd(X, 100)
            U, _, Vt = cache[key]
            glob = np.where((np.abs(U) > 1e-3).mean(0) > 0.2)[0][1:k + 1]
            out[name] = (Vt[glob].T.astype(np.float32), wi.astype(np.float32), 0.0)
    return out


def user_click_matrix(query_ev: pl.DataFrame, clog: pl.DataFrame, nI: int):
    """Rows = query events (in query_ev order); entries = the user's distinct clicked items with click ts < event ts."""
    q = query_ev.select("event_idx", "user", "ts").with_columns(pl.int_range(pl.len()).alias("r"))
    j = (q.join(clog.select("user", "item", pl.col("ts").alias("cts")), on="user")
          .filter(pl.col("cts") < pl.col("ts")).select("r", "item").unique())
    A = sp.csr_matrix((np.ones(j.height, np.float32), (j["r"].to_numpy(), j["item"].to_numpy())), shape=(q.height, nI))
    return A


def score_events(query_ev, items, clog, factors, nI):
    A = user_click_matrix(query_ev, clog, nI)
    deg = np.asarray(A.sum(1)).ravel()
    out = {}
    for name, (V, wi, tu) in factors.items():
        Aw = sp.diags(1 / np.sqrt(np.maximum(deg + tu, 1e-9))) @ A @ sp.diags(wi)
        Z = np.asarray(Aw @ V)                                     # (n_events, k)
        out[name] = np.einsum("nd,nkd->nk", Z, V[items])          # (n_events, 10)
    out["n_clicks_known"] = np.repeat(deg[:, None], 10, 1)
    return out


def mf_features(a, tr_rows, idx, clog, lab, fit_before, base_factors, Mu, du, nU, nI):
    """Full-likelihood MF trained on labelled events and extra (impression-less) clicks before `fit_before`."""
    V0, wi0, _ = base_factors
    di = np.asarray(Mu.sum(0)).ravel()
    U0 = np.asarray((sp.diags(1 / np.sqrt(du + 1e-9)) @ Mu @ sp.diags(wi0)) @ V0)
    U0 = U0 / np.abs(U0[du > 0]).mean() * 0.5
    V0 = V0 / np.abs(V0[di > 0]).mean() * 0.5
    labc = lab.filter((pl.col("c") == 1) & (pl.col("ts") < fit_before)).select("user", "item", "ts")
    extra = clog.filter(pl.col("ts") < fit_before).select("user", "item", "ts").join(labc, on=["user", "item", "ts"], how="anti")
    y = a["clicked"][tr_rows]
    ych = np.where(y.max(1) == 1, y.argmax(1) + 1, 0)
    neg_p = np.bincount(a["items"][tr_rows].ravel(), minlength=nI).astype(np.float64) if MF.get("popneg") else None
    outs = []
    for seed in MF["seeds"]:
        P, _ = fit_mf(nU, nI, a["user"][tr_rows], a["items"][tr_rows], ych, extra["user"].to_numpy(), extra["item"].to_numpy(),
                      D=V0.shape[1], lam=MF["lam"], lr=MF["lr"], epochs=MF["epochs"], U0=U0, V0=V0, seed=seed, verbose=False,
                      neg_p=neg_p, max_norm=MF.get("max_norm"))
        outs.append(mf_scores(P, a["user"][idx], a["items"][idx]))
        if MF.get("dims") and seed == MF["seeds"][0]:
            UV = (P["U"].numpy(), P["V"].numpy())
        if MF.get("imp"):
            outs[-1] = outs[-1] + (_imp_score(a, tr_rows, idx, P["V"].numpy(), nU),)
    p, s, pany = (np.mean([o[k] for o in outs], 0) for k in range(3))
    out = {"mf_p": p, "mf_s": s, "mf_pany": np.repeat(pany[:, None], 10, 1)}
    if MF.get("imp"):
        out["mf_imp"] = np.mean([o[3] for o in outs], 0)
    if MF.get("dims"):
        out["_UV"] = UV
    return out


def aligned_dims(U, V, di, ref):
    """Per-dimension utility terms u'_k * v'_k in a common basis. u.v is invariant under V -> V A, U -> U A^-T, so each fit
    group is mapped onto the reference group's item vectors (least squares over well-observed items) and then into the
    reference ICA basis. ref is created from the first (earliest, hence point-in-time safe) group."""
    from sklearn.decomposition import FastICA
    sel = di >= 20
    if ref is None:
        ica = FastICA(n_components=V.shape[1], random_state=0, max_iter=2000, whiten="unit-variance").fit(V[sel])
        W = ica.components_                     # (D, D): s = W v
        S = V[sel] @ W.T
        sk = ((S - S.mean(0)) ** 3).mean(0)
        W = W * np.where(sk < 0, -1.0, 1.0)[:, None]  # orient long tails positive
        ref = dict(V=V, sel=sel, W=W)
        A = np.eye(V.shape[1])
    else:
        both = sel & ref["sel"]
        A = np.linalg.lstsq(V[both], ref["V"][both], rcond=None)[0]
    Vr = V @ A @ ref["W"].T
    Ur = U @ np.linalg.inv(A).T @ np.linalg.inv(ref["W"])
    return Ur, Vr, ref


def _imp_score(a, tr_rows, idx, V, nU):
    """<mean item vector over the user's candidates in events tr_rows, candidate vector>."""
    imp, cnt = np.zeros((nU, V.shape[1])), np.zeros(nU)
    np.add.at(imp, a["user"][tr_rows], V[a["items"][tr_rows]].sum(1))
    np.add.at(cnt, a["user"][tr_rows], 10)
    imp /= np.maximum(cnt, 1)[:, None]
    return np.einsum("nd,nkd->nk", imp[a["user"][idx]], V[a["items"][idx]])


def event_relative(df: pl.DataFrame, cols):
    ex = []
    for c in cols:
        g = pl.col(c).over("event_idx")
        ex += [
            (pl.col(c).rank("average").over("event_idx")).alias(f"{c}_rank"),
            (pl.col(c) - g.max()).alias(f"{c}_gapmax"),
            (pl.col(c) - g.mean()).alias(f"{c}_dmean"),
            ((pl.col(c) - g.mean()) / (g.std() + 1e-9)).alias(f"{c}_z"),
            g.max().alias(f"{c}_evmax"),
            g.mean().alias(f"{c}_evmean"),
            g.std().alias(f"{c}_evstd"),
        ]
    return df.with_columns(ex)


def build_cf(split_name: str) -> pl.DataFrame:
    ev = pl.read_parquet(INTERIM / "enc_events.parquet")
    ca = pl.read_parquet(INTERIM / "enc_cands.parquet", columns=["event_idx", "item", "clicked"])
    a = dict(np.load(INTERIM / "arrays.npz"))
    nU, nI = int(a["n_users"]), int(a["n_items"])
    sp_ = make_split(ev, split_name)
    C = sp_.cutoff
    hold = sp_.holdout_events
    # clicks knowable at C (same rule as features.build_base)
    lab_ev = ev.filter(~pl.col("is_eval") & (pl.col("ts") < C)).select("event_idx", "user", "ts")
    lab = ca.join(lab_ev, on="event_idx").with_columns(pl.col("clicked").cast(pl.Int32).alias("c"))
    known_ev = ev.filter((pl.col("ts") < C) | pl.col("event_idx").is_in(hold.implode()))
    clog = click_log(known_ev, lab).filter(pl.col("ts") < C)

    fit_ev = ev.join(sp_.fit_events.to_frame(), on="event_idx")
    groups = []
    day_starts = sorted({int(T0 + ((t - T0) // DAY) * DAY) for t in fit_ev["ts"].unique().to_list()})
    for d0 in day_starts:
        groups.append((d0, fit_ev.filter((pl.col("ts") >= d0) & (pl.col("ts") < d0 + DAY))))
    groups.append((C, ev.join(hold.to_frame(), on="event_idx")))
    parts = []
    dim_ref = None
    for fit_before, qev in groups:
        with Timer(f"cf {split_name} factors<{fit_before} rows={qev.height}"):
            factors = fit_item_factors(clog.filter(pl.col("ts") < fit_before), nU, nI)
            qev = qev.sort("event_idx")
            idx = qev["event_idx"].to_numpy()
            items = a["items"][idx]
            sc = score_events(qev, items, clog, factors, nI)
            # choice-likelihood refinement of SVD factors, trained on labelled events before `fit_before`
            cf_fit = clog.filter(pl.col("ts") < fit_before).select("user", "item").unique()
            Mu = sp.csr_matrix((np.ones(cf_fit.height), (cf_fit["user"].to_numpy(), cf_fit["item"].to_numpy())), shape=(nU, nI))
            du = np.asarray(Mu.sum(1)).ravel()
            tr_rows = np.sort(lab_ev.filter(pl.col("ts") < fit_before)["event_idx"].to_numpy())
            for base, pre in REFINE_BASES.items():
                V0, wi0, _ = factors[base]
                U0 = np.asarray((sp.diags(1 / np.sqrt(du + 1e-9)) @ Mu @ sp.diags(wi0)) @ V0)
                P = refine(a, tr_rows, U0, V0)
                sc[f"{pre}_p"], sc[f"{pre}_s"], sc[f"{pre}_pany"] = score(P, a, idx)
            if MF is not None:
                bases = MF["base"] if isinstance(MF["base"], list) else [MF["base"]]
                parts_mf = [mf_features(a, tr_rows, idx, clog, lab, fit_before, factors[b], Mu, du, nU, nI) for b in bases]
                sc.update({k: np.mean([p[k] for p in parts_mf], 0) for k in parts_mf[0] if not k.startswith("_")})
                if MF.get("dims"):
                    Ug, Vg = parts_mf[0]["_UV"]
                    Ur, Vr, dim_ref = aligned_dims(Ug, Vg, np.asarray(Mu.sum(0)).ravel(), dim_ref)
                    prod = Ur[a["user"][idx]][:, None, :] * Vr[items]
                    for k in range(prod.shape[-1]):
                        sc[f"mfd{k}"] = prod[..., k]
            parts.append(pl.DataFrame({"event_idx": np.repeat(idx, 10).astype(np.int32), "item": items.ravel(),
                                       **{k: v.ravel().astype(np.float32) for k, v in sc.items()}}))
    df = pl.concat(parts)
    df = event_relative(df, [v[0] for v in VARIANTS] + [f"{p}_s" for p in REFINE_BASES.values()]
                        + (["mf_s"] if MF is not None else []) + (["mf_imp"] if MF and MF.get("imp") else []))
    return df


if __name__ == "__main__":
    import sys
    from build_features import FEAT_DIR
    tag = ""
    args = sys.argv[1:]
    if args and args[0].startswith("--set="):          # named feature set from CF_SETS
        tag = args.pop(0).split("=", 1)[1]
        configure(**CF_SETS[tag])
    for s in args:
        df = build_cf(s)
        df.write_parquet(FEAT_DIR / f"{s}_cf{tag}.parquet")
        print(s, df.shape)
