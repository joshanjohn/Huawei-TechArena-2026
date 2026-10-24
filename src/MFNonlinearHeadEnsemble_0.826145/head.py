import os
# Two-stage: frozen (aligned, ICA-basis) MF embeddings from fold models -> learned nonlinear choice head, softmax over slate + null.
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, sys
from sklearn.decomposition import FastICA
from common import *
dev = "mps"; A_ = all_clicks(); hc = np.bincount(A_[:,1], minlength=NI)
def loadP(m): return torch.load(m)
def _vn(V): return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9) if os.environ.get('COS') else V
def basis(ref):
    V = _vn(loadP(ref)["V"].numpy().astype(np.float64))
    return V, FastICA(V.shape[1], random_state=0, max_iter=3000).fit(V[hc >= np.percentile(hc, 90)]).components_
def aligned_params(model, Vref, Wica):
    P = loadP(model); V = _vn(P["V"].numpy().astype(np.float64)); U = P["U"].numpy().astype(np.float64)
    w = hc >= np.percentile(hc, 50); Am, *_ = np.linalg.lstsq(V[w], Vref[w], rcond=None)
    Va = (V @ Am) @ Wica.T; Ua = (U @ np.linalg.inv(Am).T) @ np.linalg.pinv(Wica)
    return Va.astype(np.float32), Ua.astype(np.float32), P["bi"].numpy(), P["nb"].numpy()
def prop_vectors2(Va, Ua, clicks, ev_idx):
    iv, uv, ni = prop_vectors(Va, Ua, clicks)
    Mc = sp.csr_matrix((np.ones(len(clicks)), (clicks[:,0], clicks[:,1])), shape=(NU, NI)); Mc.data[:] = 1
    nI = np.asarray(Mc.sum(0)).ravel(); nU = np.asarray(Mc.sum(1)).ravel()
    iv2 = (Mc.T @ uv) / (nI[:, None] + 3.0); uv2 = (Mc @ iv) / (nU[:, None] + 3.0)
    # users shown the item without clicking it (labelled events the model trained on)
    rows = np.repeat(t["e_user"][ev_idx], 10); cols = I[ev_idx].ravel(); nc = C[ev_idx].ravel() == 0
    Mn = sp.csr_matrix((np.ones(nc.sum()), (rows[nc], cols[nc])), shape=(NU, NI))
    nn_ = np.asarray(Mn.sum(0)).ravel(); inc = (Mn.T @ Ua) / (nn_[:, None] + 10.0)
    return iv, uv, ni, iv2.astype(np.float32), uv2.astype(np.float32), inc.astype(np.float32)
def prop_vectors(Va, Ua, clicks):
    # item position from its clickers (mean user vector) and user taste from all known clicks (mean item vector)
    Mc = sp.csr_matrix((np.ones(len(clicks)), (clicks[:,0], clicks[:,1])), shape=(NU, NI)); Mc.data[:] = 1
    ni = np.asarray(Mc.sum(0)).ravel(); nu_ = np.asarray(Mc.sum(1)).ravel()
    iv = (Mc.T @ Ua) / (ni[:, None] + 3.0); uv = (Mc @ Va) / (nu_[:, None] + 3.0)     # shrunk toward 0
    return iv.astype(np.float32), uv.astype(np.float32), np.log1p(ni).astype(np.float32)
def tensors(z, idx, cand, Va, Ua, bi, nb, prop=None):
    u = z["e_user"][idx]; H = z["e_hitem"][idx]; hm = H >= 0
    hv = (Va[np.where(hm, H, 0)] * hm[..., None]).sum(1) / np.maximum(hm.sum(1, keepdims=True), 1)
    inh = (cand[:, :, None] == H[:, None, :]).sum(2).clip(0, 3)
    return dict(u=Ua[u], v=Va[cand], b=bi[cand], n=nb[u], hv=hv.astype(np.float32), inh=inh, hl=(hm.sum(1) / 20.).astype(np.float32),
                hvec=(Va[np.where(hm, H, 0)] * hm[..., None]).astype(np.float16), hmask=hm,
                **({} if prop is None else dict(iv=prop[0][cand], uv=prop[1][u], ni=prop[2][cand])),
                **({} if prop is None or len(prop) < 4 else dict(iv2=prop[3][cand], uv2=prop[4][u], inc=prop[5][cand])))
class Head(nn.Module):
    def __init__(s, d=14, h=16, glob=0, pair=0, prop=0, nullmlp=0, nx=0):
        super().__init__(); s.glob = glob; s.pair = pair; s.prop = prop; s.nx = nx
        if nx: s.xm = nn.Sequential(nn.Linear(nx + 4, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        s.p2 = prop < 0; prop = abs(prop); s.prop = prop; s.nullmlp = nullmlp
        if nullmlp: s.nm = nn.Sequential(nn.Linear(3 * d + 2, nullmlp), nn.ReLU(), nn.Linear(nullmlp, 1))
        if prop: s.pm = nn.Sequential(nn.Linear((5 + (5 if s.p2 else 0)) * d + 1, prop), nn.ReLU(), nn.Linear(prop, prop // 2), nn.ReLU(), nn.Linear(prop // 2, 1))
        if pair: s.pmlp = nn.Sequential(nn.Linear(3 * d, pair), nn.ReLU(), nn.Linear(pair, pair // 2), nn.ReLU(), nn.Linear(pair // 2, 2)); s.pw = nn.Parameter(torch.zeros(2))
        if glob: s.mlp = nn.Sequential(nn.Linear(4 * d, glob), nn.ReLU(), nn.Linear(glob, glob // 2), nn.ReLU(), nn.Linear(glob // 2, 1))
        s.w1 = nn.Parameter(torch.randn(d, 3, h) * 0.3); s.b1 = nn.Parameter(torch.zeros(d, h)); s.w2 = nn.Parameter(torch.zeros(d, h))
        s.alpha = nn.Parameter(torch.tensor(1.0)); s.gb = nn.Parameter(torch.tensor(1.0)); s.gn = nn.Parameter(torch.tensor(1.0)); s.cn = nn.Parameter(torch.tensor(0.0))
        s.inh = nn.Parameter(torch.zeros(4)); s.hn = nn.Parameter(torch.tensor(0.0))
    def forward(s, B):
        u, v, hv = B["u"], B["v"], B["hv"]
        x = torch.stack([u.unsqueeze(1).expand_as(v), v, hv.unsqueeze(1).expand_as(v)], -1)          # b,10,d,3
        g = (torch.relu(torch.einsum("bcdi,dih->bcdh", x, s.w1) + s.b1) * s.w2).sum((-1, -2))
        sc = s.alpha * (u.unsqueeze(1) * v).sum(-1) + s.gb * B["b"] + g + s.inh[B["inh"]]
        if s.glob:
            ue = u.unsqueeze(1).expand_as(v); he = hv.unsqueeze(1).expand_as(v)
            sc = sc + s.mlp(torch.cat([ue * v, (ue - v).abs(), he * v, v], -1)).squeeze(-1)
        if s.prop:
            iv, uvb = B["iv"], B["uv"].unsqueeze(1).expand_as(v); ue = u.unsqueeze(1).expand_as(v)
            xs = [ue * iv, uvb * v, uvb * iv, (ue - iv).abs(), iv]
            if s.p2:
                iv2, inc = B["iv2"], B["inc"]; uv2 = B["uv2"].unsqueeze(1).expand_as(v)
                xs += [ue * iv2, ue * inc, (ue - inc).abs(), uv2 * v, inc]
            sc = sc + s.pm(torch.cat(xs + [B["ni"].unsqueeze(-1)], -1)).squeeze(-1)
        if s.nx:
            base = (u.unsqueeze(1) * v).sum(-1, keepdim=True)
            sc = sc + s.xm(torch.cat([B["x"].float(), base, B["b"].unsqueeze(-1), g.unsqueeze(-1), sc.unsqueeze(-1).detach() * 0], -1)).squeeze(-1)
        if s.pair:
            hvec = B["hvec"].float(); hm = B["hmask"]                                   # b,20,d
            vv = v.unsqueeze(2); hh = hvec.unsqueeze(1)                                  # b,10,1,d / b,1,20,d
            q = s.pmlp(torch.cat([vv * hh, (vv - hh).abs(), hh.expand(-1, 10, -1, -1)], -1))   # b,10,20,2
            m = hm.unsqueeze(1).unsqueeze(-1).float()
            mean_ = (q[..., 0:1] * m).sum(2) / m.sum(2).clamp(min=1)
            max_ = (q[..., 1:2] - 1e4 * (1 - m)).max(2).values * (m.sum(2) > 0)
            sc = sc + s.pw[0] * 0 + mean_.squeeze(-1) + max_.squeeze(-1)
        null = s.gn * B["n"] + s.cn + s.hn * B["hl"]
        if s.nullmlp:
            null = null + s.nm(torch.cat([u, B["uv"], hv, B["n"].unsqueeze(-1), B["hl"].unsqueeze(-1)], -1)).squeeze(-1)
        return sc, null
def to_dev(T, sl): return {k: torch.tensor(v[sl]).to(dev) for k, v in T.items()}
def fit_head(Ttr, ytr, epochs=4, bs=2048, lr=3e-3, seed=0, h=16, glob=0, pair=0, prop=0, nullmlp=0, wts=None):
    torch.manual_seed(seed); m = Head(d=Ttr['u'].shape[1], h=h, glob=glob, pair=pair, prop=prop, nullmlp=nullmlp, nx=(Ttr['x'].shape[-1] if 'x' in Ttr else 0)).to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr)
    lab = torch.tensor(np.where(ytr.sum(1) > 0, ytr.argmax(1), 10)); N = len(lab)
    for ep in range(epochs):
        perm = np.random.default_rng(seed + ep).permutation(N)
        for s0 in range(0, N, bs):
            sl = perm[s0:s0 + bs]; B = to_dev(Ttr, sl); sc, null = m(B)
            lo_ = torch.cat([sc, null[:, None]], 1)
            if wts is None: loss = F.cross_entropy(lo_, lab[sl].to(dev))
            else:
                ww = torch.tensor(wts[sl], dtype=torch.float32, device=dev); loss = (F.cross_entropy(lo_, lab[sl].to(dev), reduction="none") * ww).sum() / ww.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return m
def predict(m, T):
    out = []
    with torch.no_grad():
        for s0 in range(0, len(T["u"]), 20000):
            sc, null = m(to_dev(T, slice(s0, s0 + 20000))); out.append(torch.softmax(torch.cat([sc, null[:, None]], 1), 1)[:, :10].cpu())
    return torch.cat(out).numpy()
def fold_clicks(W, idx):
    A = all_clicks(); A = A[A[:,2] < T0 + W*DAY]
    held = t["e_user"][idx].astype(np.int64) * 10**10 + t["e_ts"][idx]
    return A[~np.isin(A[:,0].astype(np.int64) * 10**10 + A[:,2], held)]
def oof_tensors(W, Vref, Wica, pre='oof', prop=False):
    parts, ys = [], []
    for k in range(int(os.environ.get('NF', 5))):
        idx = np.load(f"{pre}_w{W}_f{k}.npz")["idx"]; Va, Ua, bi, nb = aligned_params(f"{pre}_w{W}_f{k}.pt", Vref, Wica)
        if prop == 2:
            wv_ = np.flatnonzero(day < W); fitk = wv_[(wv_ * 2654435761 % 1000003) % int(os.environ.get('NF', 5)) != k]
            pv = prop_vectors2(Va, Ua, fold_clicks(W, idx), fitk)
        else: pv = prop_vectors(Va, Ua, fold_clicks(W, idx)) if prop else None
        parts.append(tensors(t, idx, I[idx], Va, Ua, bi, nb, pv)); ys.append(C[idx])
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, np.concatenate(ys)
if __name__ == "__main__":
    Vref, Wica = basis("mfm_c5_s0.pt"); Ttr, ytr = oof_tensors(5, Vref, Wica)
    eu = t["e_user"]; ix = np.flatnonzero(day >= 5); _, fi = np.unique(eu[ix], return_index=True); te = np.sort(ix[fi])
    Tte = tensors(t, te, I[te], *aligned_params("mfm_c5_s0.pt", Vref, Wica)); yte = C[te].ravel()
    print("P(5) plain MF (same model)", round(auc(yte, np.load("dummy.npy") if False else 0) if False else 0, 4) if False else "", flush=True)
    for h, ep, gl, pr in [(32, 4, 64, 0), (32, 4, 64, 32)]:
        m = fit_head(Ttr, ytr, epochs=ep, h=h, glob=gl, pair=pr); p = predict(m, Tte)
        print(f"head h={h} ep={ep} glob={gl} pair={pr}: P(5) AUC {auc(yte, p.ravel()):.4f}", flush=True)
