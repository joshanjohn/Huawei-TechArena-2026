import os
# Head as the final listwise model: embeddings + propagation + all stacker row features (standardised).
import numpy as np, os
from head import *
from oofstack import feats, fold_of
import sys
W = int(sys.argv[1]); REF = sys.argv[2]; Vref, Wica = basis(REF); wv = np.flatnonzero(day < W)
parts, ys, Xs = [], [], []
for k in range(5):
    idx = np.load(f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.npz")["idx"]; Va, Ua, bi, nb = aligned_params(f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.pt", Vref, Wica)
    fitk = wv[fold_of(wv) != k]
    parts.append(tensors(t, idx, I[idx], Va, Ua, bi, nb, prop_vectors2(Va, Ua, fold_clicks(W, idx), fitk))); ys.append(C[idx])
    X, names = feats(t, idx, I[idx], f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.pt", wv, fitk, T0 + W*DAY); Xs.append(X.reshape(len(idx), 10, -1))
Ttr = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}; ytr = np.concatenate(ys); Xtr = np.concatenate(Xs); del parts, Xs
Va, Ua, bi, nb = aligned_params(REF, Vref, Wica); A = all_clicks(); pv = prop_vectors2(Va, Ua, A[A[:,2] < T0 + W*DAY], wv)
if W == 7:
    z = e; te = np.arange(len(e["e_user"])); cand = e["r_item"].reshape(-1, 10)
    seen = np.zeros(NU, bool); seen[t["e_user"]] = True; nb = nb.copy(); nb[~seen] = nb[np.unique(t["e_user"])].mean()
else:
    z = t; eu = t["e_user"]; ix = np.flatnonzero(day >= W); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi]); cand = I[te]
Tte = tensors(z, te, cand, Va, Ua, bi, nb, pv)
Xte, _ = feats(z, te, cand, REF, wv, wv, T0 + W*DAY); Xte = Xte.reshape(len(te), 10, -1)
keep = [i for i, n in enumerate(names) if n not in ("p", "s", "rel", "psum", "rank", "s_minus_max", "minus_2nd")]   # raw MF outputs are recomputed inside the head
mu = Xtr[..., keep].reshape(-1, len(keep)).mean(0); sd = Xtr[..., keep].reshape(-1, len(keep)).std(0) + 1e-6
Ttr["x"] = ((Xtr[..., keep] - mu) / sd).astype(np.float16); Tte["x"] = ((Xte[..., keep] - mu) / sd).astype(np.float16)
HP = dict(epochs=4, h=32, glob=64, prop=-128, nullmlp=32)
p = np.mean([predict(fit_head(Ttr, ytr, seed=s, **HP), Tte) for s in range(3)], 0)
np.save(os.environ.get("OUTP", f"headx_W{W}.npy"), p)
if W != 7: print("listwise head AUC", round(auc(C[te].ravel(), p.ravel()), 4))
