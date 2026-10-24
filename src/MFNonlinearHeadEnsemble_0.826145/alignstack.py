# OOF stacker with nonlinear-affinity features in one shared ICA basis (fold models linearly aligned to a reference).
import lightgbm as lgb, warnings, sys; warnings.filterwarnings("ignore")
import numpy as np, torch
from sklearn.decomposition import FastICA
from oofstack import feats, fold_of, params
from common import *
eu = t["e_user"]; A = all_clicks(); hc = np.bincount(A[:,1], minlength=NI)
def load(m): P = torch.load(m); return P["V"].numpy().astype(np.float64), P["U"].numpy().astype(np.float64)
def aligned(model, Vref, Wica):
    V, U = load(model); w = hc >= np.percentile(hc, 50)
    Amap, *_ = np.linalg.lstsq(V[w], Vref[w], rcond=None)        # V @ Amap ~ Vref
    Va = V @ Amap; Ua = U @ np.linalg.inv(Amap).T                   # dot products preserved
    return Va @ Wica.T, Ua @ np.linalg.pinv(Wica)                   # ICA coordinates (dot still preserved)
def emb(z, idx, cand, Va, Ua):
    u = z["e_user"][idx]; Hh = z["e_hitem"][idx]; hm = Hh >= 0
    hv = (Va[np.where(hm, Hh, 0)] * hm[..., None]).sum(1) / np.maximum(hm.sum(1, keepdims=True), 1)
    vc = Va[cand]; uu = Ua[u]
    return np.concatenate([(uu[:, None, :] * vc).reshape(-1, 14), vc.reshape(-1, 14), np.repeat(uu, 10, 0), (hv[:, None, :] * vc).reshape(-1, 14)], 1).astype(np.float32)
def run(W, ref_model, test_idx, test_z, test_cand, test_model, prior_ref_test, nround=500, seeds=3):
    Vref, _ = load(ref_model); Wica = FastICA(14, random_state=0, max_iter=3000).fit(Vref[hc >= np.percentile(hc, 90)]).components_
    wv = np.flatnonzero(day < W); Xs, ys = [], []
    for k in range(5):
        idx = np.load(f"oof_w{W}_f{k}.npz")["idx"]; other = wv[fold_of(wv) != k]
        X, names = feats(t, idx, I[idx], f"oof_w{W}_f{k}.pt", wv, other, T0 + W*DAY)
        Va, Ua = aligned(f"oof_w{W}_f{k}.pt", Vref, Wica)
        Xs.append(np.concatenate([X, emb(t, idx, I[idx], Va, Ua)], 1)); ys.append(C[idx].ravel()); print("fold", k, flush=True)
    Xtr, ytr = np.concatenate(Xs), np.concatenate(ys); del Xs
    Xte, _ = feats(test_z, test_idx, test_cand, test_model, prior_ref_test, prior_ref_test, T0 + W*DAY)
    Va, Ua = aligned(test_model, Vref, Wica); Xte = np.concatenate([Xte, emb(test_z, test_idx, test_cand, Va, Ua)], 1)
    nb_ = len(names)
    res = {}
    for lab, cols in [("base", slice(0, nb_)), ("base+emb", slice(None))]:
        res[lab] = np.mean([lgb.train(dict(params, seed=s), lgb.Dataset(Xtr[:, cols], ytr), nround).predict(Xte[:, cols]) for s in range(seeds)], 0)
    return res
if __name__ == "__main__":
    ix = np.flatnonzero(day >= 5); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi]); yte = C[te].ravel()
    res = run(5, "mfm_c5_s0.pt", te, t, I[te], "mfm_c5_s0.pt", np.flatnonzero(day < 5))
    for k, p in res.items(): print("P(5)", k, round(auc(yte, p), 4))
