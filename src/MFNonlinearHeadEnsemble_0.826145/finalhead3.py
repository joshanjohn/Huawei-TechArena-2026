import os
# Step 2 (LightGBM): stacker on all OOF rows of world W (MF + ICA-basis embedding + nested head features).
# W=5: validate on P(5).  W=7: score evaluation.csv and write the submission.
import lightgbm as lgb, warnings, sys; warnings.filterwarnings("ignore")
import numpy as np, torch
from sklearn.decomposition import FastICA
from alignstack import emb, load, hc
from oofstack import feats, fold_of, params
from common import *
W = int(sys.argv[1]); ref = sys.argv[2]; out = sys.argv[3] if len(sys.argv) > 3 else ""
def aligned(model, Vref, Wica):
    P = torch.load(model); V = P["V"].numpy().astype(np.float64); U = P["U"].numpy().astype(np.float64)
    w = hc >= np.percentile(hc, 50); Am, *_ = np.linalg.lstsq(V[w], Vref[w], rcond=None)
    return (V @ Am) @ Wica.T, (U @ np.linalg.inv(Am).T) @ np.linalg.pinv(Wica)
Vref = load(ref)[0]; Wica = FastICA(14, random_state=0, max_iter=3000).fit(Vref[hc >= np.percentile(hc, 90)]).components_
H = np.load(os.environ.get('HO', f"headoof2_w{W}.npz")); H2 = np.load(f"headoofcos_w{W}.npz"); idxs = [np.load(f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.npz")["idx"] for k in range(int(os.environ.get('NF', 5)))]
sz = np.cumsum([0] + [len(i) for i in idxs])
wv = np.flatnonzero(day < W); Xs, ys = [], []
def hfeat(h): return np.stack([h.ravel(), (h / h.sum(1, keepdims=True)).ravel(), np.repeat(h.sum(1), 10), (-h).argsort(1).argsort(1).ravel()], 1)
for k in range(int(os.environ.get('NF', 5))):
    idx = idxs[k]; other = wv[fold_of(wv) != k]
    X, names = feats(t, idx, I[idx], f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.pt", wv, other, T0 + W*DAY)
    Va, Ua = aligned(f"{os.environ.get('PRE', 'oof')}_w{W}_f{k}.pt", Vref, Wica)
    zc = np.load(f"oofcos_w{W}_f{k}.npz"); assert (zc["idx"] == idx).all()
    Xs.append(np.concatenate([X, emb(t, idx, I[idx], Va, Ua), hfeat(H["hp"][sz[k]:sz[k+1]]), hfeat(H2["hp"][sz[k]:sz[k+1]]), zc["p"].reshape(-1, 1)], 1).astype(np.float32)); ys.append(C[idx].ravel())
Xtr, ytr = np.concatenate(Xs), np.concatenate(ys); del Xs
if W == 7:
    z = e; te = np.arange(len(e["e_user"])); cand = e["r_item"].reshape(-1, 10)
else:
    z = t; eu = t["e_user"]; ix = np.flatnonzero(day >= W); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi]); cand = I[te]
Xte, _ = feats(z, te, cand, ref, wv, wv, T0 + W*DAY)
if W == 7:   # users never seen in training: their untrained null logit (0) -> use the trained mean, as in the training worlds
    P = torch.load(ref); nbm = P["nb"].numpy()[np.unique(t["e_user"])].mean(); seen = np.zeros(NU, bool); seen[t["e_user"]] = True
    unseen = np.repeat(~seen[e["e_user"]], 10); Xte[unseen, names.index("null")] = nbm
Va, Ua = aligned(ref, Vref, Wica)
Pc = torch.load(f"mfcos_c{W}.pt"); Vc = Pc["V"].numpy(); Vc = Vc / (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-6); uz = z["e_user"][te]
nbc = Pc["nb"].numpy().copy()
if W == 7: nbc[~seen] = nbc[np.unique(t["e_user"])].mean()
sc_ = np.einsum("ed,ecd->ec", Pc["U"].numpy()[uz], Vc[cand]) + Pc["bi"].numpy()[cand]; lo_ = np.concatenate([sc_, nbc[uz][:, None]], 1); lo_ -= lo_.max(1, keepdims=True)
pc = (np.exp(lo_) / np.exp(lo_).sum(1, keepdims=True))[:, :10]
Xte = np.concatenate([Xte, emb(z, te, cand, Va, Ua), hfeat(H["test"]), hfeat(H2["test"]), pc.reshape(-1, 1)], 1).astype(np.float32)
print("rows train", len(ytr), "test", len(Xte), flush=True)
p = np.mean([lgb.train(dict(params, seed=s), lgb.Dataset(Xtr, ytr), 500).predict(Xte) for s in range(5)], 0)
if W != 7:
    np.save(f"stack3_P{W}.npy", p); yte = C[te].ravel(); print(f"P({W}) final stack AUC {auc(yte, p):.4f} | head {auc(yte, H['test'].ravel()):.4f} | cos head {auc(yte, H2['test'].ravel()):.4f} | heads avg {auc(yte, (H['test'] + H2['test']).ravel()):.4f}")
else:
    rowids = open("eval.rowids.txt").read().split("\n")
    assert len(rowids) == len(p) == 529390 and len(set(rowids)) == len(rowids) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    with open(out, "w") as f:
        f.write("rowid,predicted_probability\n")
        for r, v in zip(rowids, p): f.write(f"{r},{v:.8f}\n")
    print("wrote", out, "mean", p.mean())
