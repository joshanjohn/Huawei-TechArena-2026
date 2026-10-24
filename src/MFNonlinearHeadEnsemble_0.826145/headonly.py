# Head (propagation + null MLP) trained on a base's out-of-fold rows, applied to that base's full model; 3 seeds averaged.
import sys, numpy as np
from head import *
W, PRE, REF, OUT = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
HP = dict(epochs=4, h=32, glob=64, prop=-128, nullmlp=32)
Vref, Wica = basis(REF); Ttr, ytr = oof_tensors(W, Vref, Wica, PRE, prop=2)
Va, Ua, bi, nb = aligned_params(REF, Vref, Wica); A = all_clicks()
pv = prop_vectors2(Va, Ua, A[A[:, 2] < T0 + W * DAY], np.flatnonzero(day < W))
if W == 7:
    Ie = e["r_item"].reshape(-1, 10); seen = np.zeros(NU, bool); seen[t["e_user"]] = True; nb = nb.copy(); nb[~seen] = nb[seen].mean()
    Tt = tensors(e, np.arange(len(Ie)), Ie, Va, Ua, bi, nb, pv)
else:
    eu = t["e_user"]; ix = np.flatnonzero(day >= W); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi]); Tt = tensors(t, te, I[te], Va, Ua, bi, nb, pv)
p = np.mean([predict(fit_head(Ttr, ytr, seed=s, **HP), Tt) for s in range(3)], 0); np.save(OUT, p)
if W != 7: print(PRE, "head AUC", round(auc(C[te].ravel(), p.ravel()), 4), flush=True)
