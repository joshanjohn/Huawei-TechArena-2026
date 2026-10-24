import os
# Nested OOF head (propagation + null MLP) predictions for world W rows, plus a 3-seed head for the test set.
import sys, numpy as np
from head import *
W = int(sys.argv[1]); ref = sys.argv[2]; out = sys.argv[3]
HP = dict(epochs=4, h=32, glob=64, prop=-128, nullmlp=32)
Vref, Wica = basis(ref)
parts, ys = [], []
for k in range(int(os.environ.get('NF', 5))):
    idx = np.load(f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.npz")["idx"]; Va, Ua, bi, nb = aligned_params(f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.pt", Vref, Wica)
    wv_ = np.flatnonzero(day < W); fitk = wv_[(wv_ * 2654435761 % 1000003) % int(os.environ.get('NF', 5)) != k]
    parts.append(tensors(t, idx, I[idx], Va, Ua, bi, nb, prop_vectors2(Va, Ua, fold_clicks(W, idx), fitk))); ys.append(C[idx])
hp = []
for k in range(int(os.environ.get('NF', 5))):
    tr = {key: np.concatenate([parts[j][key] for j in range(int(os.environ.get('NF', 5))) if j != k]) for key in parts[0]}
    hp.append(predict(fit_head(tr, np.concatenate([ys[j] for j in range(int(os.environ.get('NF', 5))) if j != k]), seed=k, **HP), parts[k])); print("nested", k, flush=True)
    del tr
full = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}; yfull = np.concatenate(ys); del parts
Va, Ua, bi, nb = aligned_params(ref, Vref, Wica); A = all_clicks()
pv = prop_vectors2(Va, Ua, A[A[:,2] < T0 + W*DAY], np.flatnonzero(day < W))
if W == 7:
    Ie = e["r_item"].reshape(-1, 10); Tt = tensors(e, np.arange(len(Ie)), Ie, Va, Ua, bi, nb, pv)
    seen = np.zeros(NU, bool); seen[t["e_user"]] = True; uns = ~seen[e["e_user"]]; Tt["n"][uns] = nb[np.unique(t["e_user"])].mean()
else:
    eu = t["e_user"]; ix = np.flatnonzero(day >= W); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi]); Tt = tensors(t, te, I[te], Va, Ua, bi, nb, pv)
pt = np.mean([predict(fit_head(full, yfull, seed=10 + s, **HP), Tt) for s in range(3)], 0)
np.savez(out, hp=np.concatenate(hp), test=pt)
if W != 7: print("head ensemble on test AUC", round(auc(C[te].ravel(), pt.ravel()), 4))
