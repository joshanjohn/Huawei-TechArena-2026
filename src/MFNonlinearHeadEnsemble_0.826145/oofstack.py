import os
# Out-of-fold stacker: features for every event in a "world" (days < W) from fold models that never saw it.
import warnings, sys; warnings.filterwarnings("ignore")
import numpy as np, torch
from common import *
A_ = all_clicks(); eu = t["e_user"]
def fold_of(idx, nfold=None):
    nfold = nfold or int(os.environ.get('NF', 5)); return (idx * 2654435761 % 1000003) % nfold
def prior_exposure_seq(z, idx, cand, ref_idx):
    """(user,item) impressions/clicks among reference train events strictly earlier than each target event."""
    ru = np.repeat(t["e_user"][ref_idx], 10).astype(np.int64); rts = np.repeat(t["e_ts"][ref_idx], 10)
    key = ru * NI + I[ref_idx].ravel(); o = np.lexsort((rts, key)); ks, ts_, cs = key[o], rts[o], C[ref_idx].ravel()[o]
    cc = np.r_[0, np.cumsum(cs)]
    q = np.repeat(z["e_user"][idx], 10).astype(np.int64) * NI + cand.ravel(); qt = np.repeat(z["e_ts"][idx], 10)
    lo = np.searchsorted(ks, q, "left"); hi = np.searchsorted(ks, q, "right")
    # count entries with ts < qt inside [lo, hi): combined key (key, ts) search
    comb = ks.astype(np.float64) * 1e10 + ts_; qc = q.astype(np.float64) * 1e10 + qt
    hi2 = np.searchsorted(comb, qc, "left"); hi2 = np.clip(hi2, lo, hi)
    return (hi2 - lo).reshape(cand.shape), (cc[hi2] - cc[lo]).reshape(cand.shape)
def feats(z, idx, cand, model, prior_ref, user_ref, cut_ts):
    P = torch.load(model); V = P["V"].numpy(); U = P["U"].numpy(); bi = P["bi"].numpy(); nb = P["nb"].numpy()
    u = z["e_user"][idx]; H = z["e_hitem"][idx]; HT = z["e_hts"][idx]; hl = z["e_hlen"][idx].astype(int); ts = z["e_ts"][idx]
    s = np.einsum("ed,ecd->ec", U[u], V[cand]) + bi[cand]
    lo = np.concatenate([s, nb[u][:, None]], 1); lo -= lo.max(1, keepdims=True); ex = np.exp(lo); p = ex[:, :10] / ex.sum(1, keepdims=True)
    f = {"p": p, "s": s, "s_minus_max": s - s.max(1, keepdims=True), "rank": (-s).argsort(1).argsort(1), "rel": p / p.sum(1, keepdims=True),
         "psum": np.repeat(p.sum(1, keepdims=True), 10, 1), "null": np.repeat(nb[u][:, None], 10, 1), "ibias": bi[cand], "vnorm": np.linalg.norm(V[cand], axis=2),
         "unorm": np.repeat(np.linalg.norm(U[u], axis=1)[:, None], 10, 1)}
    srt = np.sort(p, 1); f["minus_2nd"] = p - srt[:, -2:-1]
    hm = H >= 0; Hs = np.where(hm, H, 0); Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    hv = (Vn[Hs] * hm[..., None]).sum(1); hv /= np.linalg.norm(hv, axis=1, keepdims=True) + 1e-9
    f["cos_mean"] = np.where(hl[:, None] > 0, np.einsum("ecd,ed->ec", Vn[cand], hv), -2)
    eq = cand[:, :, None] == H[:, None, :]; f["inh"] = eq.sum(2)
    lp = np.where(eq, np.arange(20)[None, None, :], -1).max(2); f["cand_pos_from_end"] = np.where(lp >= 0, hl[:, None] - lp, 99)
    f["hl"] = np.repeat(hl[:, None], 10, 1)
    g = np.where(hl > 0, ts - HT[np.arange(len(idx)), np.maximum(hl - 1, 0)], -1); f["gap_last"] = np.repeat(np.log1p(np.maximum(g, 0) / 60)[:, None], 10, 1)
    imp, clk = prior_exposure_seq(z, idx, cand, prior_ref); f["prior_imp"] = imp; f["prior_clk"] = clk
    allimp = np.bincount(I.ravel(), minlength=NI); f["i_imp"] = np.log1p(allimp[cand])
    ue = np.bincount(eu[user_ref], minlength=NU); uc = np.bincount(eu[user_ref], C[user_ref].sum(1), NU)
    f["u_rate"] = np.repeat(((uc[u] + 3.15) / (ue[u] + 5))[:, None], 10, 1); f["u_ev"] = np.repeat(np.log1p(ue[u])[:, None], 10, 1)
    names = list(f); return np.stack([np.asarray(f[k], np.float32).reshape(-1) for k in names], 1), names
def world_oof(W):
    Xs, ys, idxs = [], [], []
    for k in range(int(os.environ.get('NF', 5))):
        z = np.load(f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.npz"); idx = z["idx"]
        wv = np.flatnonzero(day < W); other = wv[fold_of(wv) != k]
        X, names = feats(t, idx, I[idx], f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.pt", wv, other, T0 + W*DAY)
        Xs.append(X); ys.append(C[idx].ravel()); idxs.append(idx)
    return np.concatenate(Xs), np.concatenate(ys), names
params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1)
if __name__ == "__main__":
    import lightgbm as lgb
    Xtr, ytr, names = world_oof(5)
    print("OOF world-5 MF AUC", round(auc(ytr, Xtr[:, names.index("p")]), 4), "rows", len(ytr), flush=True)
    ix = np.flatnonzero(day >= 5); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi]); yte = C[te].ravel()
    wv = np.flatnonzero(day < 5)
    for mdl in ["mfm_c5_s0.pt"]:
        Xte, _ = feats(t, te, I[te], mdl, wv, wv, T0 + 5*DAY)
        print("P(5) MF alone", mdl, round(auc(yte, Xte[:, names.index("p")]), 4))
        p = np.mean([lgb.train(dict(params, seed=s), lgb.Dataset(Xtr, ytr), 400).predict(Xte) for s in range(3)], 0)
        print("P(5) OOF-stacker", round(auc(yte, p), 4), flush=True)
    # baseline with identical features: stacker on day-4 events scored by the cut-4 model
    d4 = np.flatnonzero(day == 4); w4 = np.flatnonzero(day < 4)
    Xb, _ = feats(t, d4, I[d4], "mfm_c4_s0.pt", w4, w4, T0 + 4*DAY)
    pb = np.mean([lgb.train(dict(params, seed=s), lgb.Dataset(Xb, C[d4].ravel()), 400).predict(Xte) for s in range(3)], 0)
    print("P(5) day-4 stacker (same features)", round(auc(yte, pb), 4))
    pc = np.mean([lgb.train(dict(params, seed=s), lgb.Dataset(np.concatenate([Xtr, Xb]), np.concatenate([ytr, C[d4].ravel()])), 400).predict(Xte) for s in range(3)], 0)
    print("P(5) OOF + day-4 combined", round(auc(yte, pc), 4))
