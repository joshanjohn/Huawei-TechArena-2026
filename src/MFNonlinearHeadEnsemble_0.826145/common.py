import numpy as np, scipy.sparse as sp
from sklearn.metrics import roc_auc_score as auc
T0 = 1737331200; DAY = 86400
t = dict(np.load("train.npz")); e = dict(np.load("eval.npz"))
I = t["r_item"].reshape(-1,10); C = t["r_click"].reshape(-1,10)
day = (t["e_ts"] - T0)//DAY
NU, NI = 54457, 50000
import os
SIM = os.environ.get("SIM")
if SIM:
    _z = np.load(SIM); C = _z["C"].reshape(-1,10); _SIMCLK = _z["clicks"]
def all_clicks():
    if SIM: return _SIMCLK
    def cl(z):
        u = np.repeat(z["e_user"], 20); i = z["e_hitem"].ravel(); ts = z["e_hts"].ravel(); m = i >= 0
        return np.stack([u[m], i[m], ts[m]], 1)
    return np.unique(np.concatenate([cl(t), cl(e)]), axis=0)
def split(cut):
    fit = np.flatnonzero(day < cut); te = np.flatnonzero(day >= cut)
    _, fi = np.unique(t["e_user"][te], return_index=True)
    return fit, te, te[np.sort(fi)]
def report(name, S, te, tf):
    """S: score array (E,10) defined for test events"""
    a1 = auc(C[te].ravel(), S[te].ravel()); a2 = auc(C[tf].ravel(), S[tf].ravel())
    print(f"{name:40s} all {a1:.4f} first {a2:.4f}", flush=True)
    return a2
def hist_matrix(z, idx, weights=None):
    H = z["e_hitem"][idx]; m = H >= 0
    r = np.repeat(np.arange(len(idx)), 20).reshape(-1,20)[m]
    w = np.ones(m.sum()) if weights is None else weights[m]
    return sp.csr_matrix((w, (r, H[m])), shape=(len(idx), NI))
def gather_scores(Hm, G, cands, chunk=20000):
    out = np.zeros(cands.shape, np.float32)
    for s in range(0, Hm.shape[0], chunk):
        P = (Hm[s:s+chunk] @ G)
        P = P.toarray() if sp.issparse(P) else P
        out[s:s+chunk] = np.take_along_axis(P, cands[s:s+chunk], 1)
    return out
