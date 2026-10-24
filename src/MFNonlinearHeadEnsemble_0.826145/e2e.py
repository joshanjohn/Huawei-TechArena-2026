import os
# End-to-end fine-tuning: start from (aligned MF embeddings + head trained on out-of-fold rows), then train embeddings AND head jointly
# on the fit window with small learning rates, anchoring embeddings to their start. Propagated vectors are recomputed each epoch.
import sys, time, argparse, numpy as np, torch, torch.nn.functional as F
from head import *
ap = argparse.ArgumentParser()
ap.add_argument("--W", type=int, default=5); ap.add_argument("--ref", default="mfm_c5_s0.pt"); ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--lre", type=float, default=5e-4); ap.add_argument("--lrh", type=float, default=1e-4); ap.add_argument("--anchor", type=float, default=1.0)
ap.add_argument("--out", default=""); ap.add_argument("--headcache", default="")
a = ap.parse_args(); W = a.W
HP = dict(epochs=4, h=32, glob=64, prop=-128, nullmlp=32)
Vref, Wica = basis(a.ref)
if a.headcache and os.path.exists(a.headcache): head = torch.load(a.headcache, weights_only=False)
else:
    Ttr, ytr = oof_tensors(W, Vref, Wica, os.environ.get('PRE', 'oof'), prop=2); torch.manual_seed(0); head = fit_head(Ttr, ytr, **HP); del Ttr
    if a.headcache: torch.save(head, a.headcache)
Va, Ua, bi, nb = aligned_params(a.ref, Vref, Wica)
seen = np.zeros(NU, bool); seen[t["e_user"][day < W]] = True; nb = nb.copy(); nb[~seen] = nb[seen].mean()
V = torch.nn.Parameter(torch.tensor(Va).to(dev)); U = torch.nn.Parameter(torch.tensor(Ua).to(dev))
Bb = torch.nn.Parameter(torch.tensor(bi, dtype=torch.float32).to(dev)); Nb = torch.nn.Parameter(torch.tensor(nb, dtype=torch.float32).to(dev))
V0, U0 = V.detach().clone(), U.detach().clone()
eu = t["e_user"]; fit = np.flatnonzero(day < W); A = all_clicks(); Wu = A[A[:, 2] < T0]; clicksW = A[A[:, 2] < T0 + W * DAY]
Ufit = np.concatenate([eu[fit], Wu[:, 0]]); real = np.r_[np.ones(len(fit), bool), np.zeros(len(Wu), bool)]
Hfit = np.concatenate([t["e_hitem"][fit], np.full((len(Wu), 20), -1)]); lab_real = np.where(C[fit].sum(1) > 0, C[fit].argmax(1), 10); pool = I[fit].ravel()
Ht = torch.tensor(np.where(Hfit >= 0, Hfit, 0)).to(dev); Hm = torch.tensor(Hfit >= 0).to(dev); Ut = torch.tensor(Ufit).to(dev); Rt = torch.tensor(real).to(dev)
fu = torch.bincount(Ut, minlength=NU).float().clamp(min=1); fv = torch.bincount(torch.tensor(I[fit].ravel()).to(dev), minlength=NI).float().clamp(min=1)
opt = torch.optim.Adam([{"params": [V, U, Bb, Nb], "lr": a.lre}, {"params": head.parameters(), "lr": a.lrh}])
def prop_t():
    pv = prop_vectors2(V.detach().cpu().numpy().astype(np.float64), U.detach().cpu().numpy().astype(np.float64), clicksW, fit)
    return [torch.tensor(np.asarray(x, np.float32)).to(dev) for x in pv]
def bd(u, cand, h, hm, P):
    iv, uv, ni, iv2, uv2, inc = P
    hv = (V[h] * hm.unsqueeze(-1)).sum(1) / hm.sum(1, keepdim=True).clamp(min=1)
    inh = (cand.unsqueeze(-1) == torch.where(hm, h, -1).unsqueeze(1)).sum(-1).clamp(0, 3)
    return dict(u=U[u], v=V[cand], b=Bb[cand], n=Nb[u], hv=hv, inh=inh, hl=hm.sum(1).float() / 20., iv=iv[cand], uv=uv[u], ni=ni[cand], iv2=iv2[cand], uv2=uv2[u], inc=inc[cand])
def predict_set(z, idx, cand_np, P):
    head.eval(); out = []
    with torch.no_grad():
        for s0 in range(0, len(idx), 20000):
            j = idx[s0:s0 + 20000]; H = z["e_hitem"][j]
            sc, nl = head(bd(torch.tensor(z["e_user"][j]).to(dev), torch.tensor(cand_np[s0:s0 + 20000], dtype=torch.long).to(dev),
                             torch.tensor(np.where(H >= 0, H, 0)).to(dev), torch.tensor(H >= 0).to(dev), P))
            out.append(torch.softmax(torch.cat([sc, nl[:, None]], 1), 1)[:, :10].cpu())
    head.train(); return torch.cat(out).numpy()
if W < 7:
    ix = np.flatnonzero(day >= W); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi]); yte = C[te].ravel()
    P = prop_t(); p0 = predict_set(t, te, I[te], P); print(f"start AUC {auc(yte, p0.ravel()):.4f}", flush=True); best = auc(yte, p0.ravel())
    if a.out: np.save(a.out, p0)
for ep in range(a.epochs):
    P = prop_t()
    rc = np.random.choice(pool, (len(Wu), 10)); pp = np.random.randint(0, 10, len(Wu)); rc[np.arange(len(Wu)), pp] = Wu[:, 1]
    Cand = torch.tensor(np.concatenate([I[fit], rc])).to(dev); Lab = torch.tensor(np.concatenate([lab_real, pp])).to(dev)
    perm = torch.randperm(len(Ufit), device=dev); t0 = time.time()
    for s0 in range(0, len(perm), 4096):
        j = perm[s0:s0 + 4096]; u = Ut[j]; c = Cand[j]; r = Rt[j]
        sc, nl = head(bd(u, c, Ht[j], Hm[j], P)); nl = torch.where(r, nl, torch.full_like(nl, -30.))
        loss = F.cross_entropy(torch.cat([sc, nl[:, None]], 1), Lab[j])
        reg = a.anchor * ((U[u] - U0[u]).pow(2).sum(1) * fu[u].pow(-0.5)).mean() * 0.15 + a.anchor * ((V[c] - V0[c]).pow(2).sum(-1) * fv[c].pow(-0.5)).mean() * 0.4
        opt.zero_grad(); (loss + reg).backward(); opt.step()
    msg = f"ep {ep} {time.time() - t0:.0f}s"
    if W < 7:
        p = predict_set(t, te, I[te], prop_t()); au = auc(yte, p.ravel()); msg += f" | P({W}) AUC {au:.4f}"
        if au > best and a.out: best = au; np.save(a.out, p)
    print(msg, flush=True)
if W == 7 and a.out:
    Ie = e["r_item"].reshape(-1, 10); seen7 = np.zeros(NU, bool); seen7[t["e_user"]] = True
    with torch.no_grad(): Nb[torch.tensor(~seen7).to(dev)] = Nb[torch.tensor(seen7).to(dev)].mean()
    np.save(a.out, predict_set(e, np.arange(len(Ie)), Ie, prop_t()))
