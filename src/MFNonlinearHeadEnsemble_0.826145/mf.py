# Conditional-logit matrix factorisation: softmax over 10 candidates + per-user "no click" option.
import numpy as np, torch, torch.nn.functional as F, time, argparse
from common import *
p = argparse.ArgumentParser()
p.add_argument("--d", type=int, default=16); p.add_argument("--epochs", type=int, default=20)
p.add_argument("--lr", type=float, default=5e-3); p.add_argument("--l2u", type=float, default=1e-3)
p.add_argument("--l2v", type=float, default=1e-3); p.add_argument("--bs", type=int, default=4096)
p.add_argument("--cut", type=int, default=6); p.add_argument("--warm", type=int, default=0)
p.add_argument("--loss", default="softmax"); p.add_argument("--final", action="store_true")
p.add_argument("--save", default=""); p.add_argument("--neg", default="pop"); p.add_argument("--init", default="svd"); p.add_argument("--seed", type=int, default=0); p.add_argument("--uinit", type=float, default=0.0); p.add_argument("--vscale", type=float, default=1.0); p.add_argument("--cos", type=float, default=0); p.add_argument("--snap", type=int, default=-1); p.add_argument("--lr2", type=float, default=5e-4); p.add_argument("--resample", type=int, default=0); p.add_argument("--kcopy", type=int, default=1); p.add_argument("--nneg", type=int, default=9); p.add_argument("--l2b", type=float, default=0.0); p.add_argument("--regmode", default="occ"); p.add_argument("--fix", default=""); p.add_argument("--nu", type=float, default=1.0); p.add_argument("--bce", type=float, default=0.0); p.add_argument("--anchor", type=float, default=0.0); p.add_argument("--bag", type=float, default=0.0); p.add_argument("--rep", type=int, default=0); p.add_argument("--sgld", type=int, default=0); p.add_argument("--eps", type=float, default=1e-4); p.add_argument("--temp", type=float, default=1.0); p.add_argument("--burn", type=int, default=1); p.add_argument("--predout", default=""); p.add_argument("--pscale", type=float, default=1.0); p.add_argument("--popprior", type=int, default=0); p.add_argument("--l2n", type=float, default=0.0); p.add_argument("--optim", default="adam"); p.add_argument("--fold", type=int, default=-1); p.add_argument("--nfold", type=int, default=5); p.add_argument("--world", type=int, default=7); p.add_argument("--ucos", type=float, default=0); p.add_argument("--initw", default="bin"); p.add_argument("--savepred", default=""); p.add_argument("--dist", default=""); p.add_argument("--icainit", type=int, default=0); p.add_argument("--beta", type=float, default=1.0); p.add_argument("--axmlp", type=int, default=0); p.add_argument("--axdrop", type=float, default=0.0); p.add_argument("--vsq", type=int, default=0); p.add_argument("--usq", type=int, default=0); p.add_argument("--l2nb", type=float, default=0.0); p.add_argument("--gamma", type=float, default=1.9)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "mps"
fit, te, tf = split(a.cut)
if a.final: fit = np.arange(len(day))
cut_ts = T0 + a.cut*DAY if not a.final else T0 + 7*DAY
eu = t["e_user"]
# training "events": real fit events, plus optional pseudo-events from history clicks w/o impressions
if a.fold >= 0:
    wv = np.flatnonzero(day < a.world); fid = (wv * 2654435761 % 1000003) % a.nfold
    te = wv[fid == a.fold]; fit = wv[fid != a.fold]; _, _fi = np.unique(eu[te], return_index=True); tf = te[np.sort(_fi)]
    cut_ts = T0 + a.world*DAY
    _held = set(zip(eu[te].tolist(), t["e_ts"][te].tolist()))
if a.bag: fit = np.sort(np.random.choice(fit, int(len(fit)*(1-a.bag)), replace=False))
U_ = eu[fit]; Cand = I[fit]; Y = C[fit].astype(np.int64)
lab = np.where(Y.sum(1) > 0, Y.argmax(1), 10)  # 10 = no click
real = np.ones(len(fit), bool)
if a.warm:
    A = all_clicks(); A = A[A[:,2] < T0]   # warm-up clicks (not in train impressions)
    A = np.repeat(A, a.kcopy, 0)
    n = len(A); rc = np.random.randint(0, NI, (n, 10)) if a.neg == 'uni' else np.random.choice(I[fit].ravel(), (n, 10)); pos = np.random.randint(0, 10, n)
    rc[np.arange(n), pos] = A[:,1]
    U_ = np.concatenate([U_, A[:,0]]); Cand = np.concatenate([Cand, rc]); lab = np.concatenate([lab, pos])
    real = np.concatenate([real, np.zeros(n, bool)])
    print("pseudo events", n)
Ut = torch.tensor(U_).to(dev); Ct = torch.tensor(Cand, dtype=torch.long).to(dev); Lt = torch.tensor(lab).to(dev)
Rt = torch.tensor(real).to(dev)
def repfeat(H, Cd):
    eq = Cd[:,:,None] == H[:,None,:]; cnt = eq.sum(2).clip(0,3)
    L = (H >= 0).sum(1)[:,None]; lp = np.where(eq, np.arange(H.shape[1])[None,None,:], -1).max(2)
    rb = np.where(lp >= 0, np.clip(np.log2(np.maximum(L - lp, 1)).astype(int) + 1, 1, 5), 0)
    return cnt * 6 + rb
if a.rep:
    RF = torch.tensor(np.concatenate([repfeat(t["e_hitem"][fit], I[fit]), np.zeros((len(Cand) - len(fit), 10), int)]), dtype=torch.long).to(dev)
    RFte = torch.tensor(repfeat(t["e_hitem"], I), dtype=torch.long).to(dev)
else:
    RF = torch.zeros(Cand.shape, dtype=torch.long, device=dev); RFte = torch.zeros(I.shape, dtype=torch.long, device=dev)
repw = torch.nn.Parameter(torch.zeros(24, device=dev))
class AxMLP(torch.nn.Module):   # per-axis nonlinear interaction g_k(u_k, v_k), summed over axes
    def __init__(s, d, h):
        super().__init__(); s.w1 = torch.nn.Parameter(torch.randn(d, 2, h) * 0.5); s.b1 = torch.nn.Parameter(torch.zeros(d, h)); s.w2 = torch.nn.Parameter(torch.zeros(d, h))
    def forward(s, uu, vv):   # uu (B,d) vv (B,10,d)
        x = torch.stack([uu.unsqueeze(1).expand_as(vv), vv], -1)          # B,10,d,2
        hdn = torch.relu(torch.einsum("bcdi,dih->bcdh", x, s.w1) + s.b1)
        return (hdn * s.w2).sum((-1, -2))
axm = AxMLP(a.d, a.axmlp).to(dev) if a.axmlp else None
gv = torch.nn.Parameter(torch.full((a.d,), -5.0, device=dev)); gu = torch.nn.Parameter(torch.full((a.d,), -5.0, device=dev))   # per-axis coefficients on v_k^2 (item) and u_k^2 (null)
_imp = np.bincount(I.ravel(), minlength=NI) + 1   # exposure is unlabeled: use all train slates (+ eval slates in final mode)
_eimp = np.bincount(dict(np.load("eval.npz"))["r_item"], minlength=NI) if a.final else 0
pbin = torch.tensor(np.clip(((np.log(_imp + _eimp) - 2.5) / 0.25).astype(int), 0, 23), dtype=torch.long, device=dev)
pop_b = torch.nn.Parameter(torch.zeros(24, device=dev)); pop_v = torch.nn.Parameter(torch.zeros(24, a.d, device=dev))
from scipy.sparse.linalg import svds
Aall = all_clicks(); Aall = Aall[Aall[:,2] < cut_ts]
if a.fold >= 0:   # drop held-out events' own clicks (they leak via later histories)
    _k = Aall[:,0].astype(np.int64) * 10**10 + Aall[:,2]; _h = np.array([u * 10**10 + s_ for u, s_ in _held], np.int64)
    Aall = Aall[~np.isin(_k, _h)]
Msp = sp.csr_matrix((np.ones(len(Aall)), (Aall[:,0], Aall[:,1])), shape=(NU, NI)); Msp.data[:] = 1
Mw = Msp.astype(np.float64)
if a.initw != "bin":
    _ni = np.asarray(Mw.sum(0)).ravel(); _nu = np.asarray(Mw.sum(1)).ravel()
    if a.initw == "colnorm": Mw = Mw @ sp.diags(1 / np.sqrt(_ni + 1))
    elif a.initw == "rownorm": Mw = sp.diags(1 / np.sqrt(_nu + 1)) @ Mw
    elif a.initw == "both": Mw = sp.diags(1 / np.sqrt(_nu + 1)) @ Mw @ sp.diags(1 / np.sqrt(_ni + 1))
    elif a.initw == "idf": Mw = Mw @ sp.diags(np.log(NU / (_ni + 1)))
    elif a.initw.startswith("pow"):
        _a, _b = map(float, a.initw[3:].split("_")); Mw = sp.diags((_nu + 1) ** -_a) @ Mw @ sp.diags((_ni + 1) ** -_b)
    elif a.initw == "pmi":
        tot = Mw.sum(); Mc = Mw.tocoo(); v = np.log(tot / ((_nu[Mc.row] + 1) * (_ni[Mc.col] + 1)) + 1e-9) + 1.0
        Mw = sp.csr_matrix((np.maximum(v, 0), (Mc.row, Mc.col)), shape=Mw.shape)
_, _, Vt_ = svds(Mw, k=a.d); Vn = Vt_.T / (np.linalg.norm(Vt_.T, axis=1, keepdims=True) + 1e-9)
if a.icainit:
    from sklearn.decomposition import FastICA
    _hc = np.asarray(Msp.sum(0)).ravel(); _W = FastICA(a.d, random_state=0, max_iter=3000).fit(Vn[_hc >= np.percentile(_hc, 90)]).components_
    _W = _W / np.linalg.norm(_W, axis=1, keepdims=True); Vn = Vn @ _W.T; Vn /= np.linalg.norm(Vn, axis=1, keepdims=True) + 1e-9
Vinit = torch.tensor(Vn, dtype=torch.float32)
Un = Msp @ Vn; Un /= np.linalg.norm(Un, axis=1, keepdims=True) + 1e-9
V = torch.nn.Parameter((Vinit*a.vscale).to(dev)); V0 = V.detach().clone(); Uu = torch.nn.Parameter((torch.tensor(Un, dtype=torch.float32)*a.uinit + torch.randn(NU, a.d)*0.01).to(dev))
bi = torch.nn.Parameter(torch.zeros(NI, device=dev)); nb = torch.nn.Parameter(torch.zeros(NU, device=dev))
if a.fix:
    TP = torch.load("mf_c6.pt")
    if "V" in a.fix: V.data = TP["V"].to(dev); bi.data = TP["bi"].to(dev)
    if "U" in a.fix: Uu.data = (TP["U"]*a.gamma).to(dev)
_O = {'adam': torch.optim.Adam, 'adagrad': torch.optim.Adagrad, 'sgd': lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9), 'rms': torch.optim.RMSprop}[a.optim]
opt = _O([x for x, k in [(V,"V"), (Uu,"U"), (bi,"V"), (nb,"n"), (repw,"r"), (pop_b,"p"), (pop_v,"p")] if k not in a.fix] + (list(axm.parameters()) if a.axmlp else []) + [gv, gu], lr=a.lr)
def score(u, c, rf=None):
    v = V[c] + (pop_v[pbin[c]] if a.popprior == 2 else 0)
    rep = repw[rf] if (a.rep and rf is not None) else 0
    if a.cos: v = a.cos * v / (v.norm(dim=-1, keepdim=True) + 1e-6)
    uu = Uu[u]
    if a.dist:
        diff = uu.unsqueeze(1) - v
        if a.dist == "l1": d_ = diff.abs().sum(-1)
        elif a.dist == "l2": d_ = (diff.pow(2).sum(-1) + 1e-6).sqrt()
        elif a.dist == "sq": d_ = diff.pow(2).sum(-1)
        elif a.dist == "huber": d_ = F.smooth_l1_loss(uu.unsqueeze(1).expand_as(v), v, reduction="none", beta=0.5).sum(-1)
        return -a.beta * d_ + bi[c] + rep
    if a.ucos: uu = a.ucos * uu / (uu.norm(dim=-1, keepdim=True) + 1e-6)
    out = (uu.unsqueeze(1) * v).sum(-1) + bi[c] + rep
    if a.vsq: out = out - (v.pow(2) * F.softplus(gv)).sum(-1)
    if a.axmlp: out = out + axm(uu, v)
    return out + (pop_b[pbin[c]] if a.popprior else 0)
Ute = torch.tensor(eu).to(dev); Ite = torch.tensor(I, dtype=torch.long).to(dev)
SN = []; snaps = []
def evaluate():
    with torch.no_grad():
        s = score(Ute[te], Ite[te], RFte[te]); null = nb[Ute[te]] + ((Uu[Ute[te]].pow(2) * F.softplus(gu)).sum(-1) if a.usq else 0)
        pr = (torch.sigmoid(s - null[:, None]) if a.loss == "bce" else torch.softmax(torch.cat([s, null[:,None]], 1), 1)[:, :10]).cpu().numpy()
    S = np.zeros(I.shape, np.float32); S[te] = pr
    r = report("  softmax prob", S, te, tf)
    if a.savepred: np.save(a.savepred.replace(".npy", f"_ep{ep}.npy"), S[tf])
    if a.snap >= 0 and ep >= a.snap:
        SN.append(S); report("  snapshot avg %d" % len(SN), np.mean(SN, 0), te, tf)
    return r
N = len(lab)
fu = torch.bincount(Ut, minlength=NU).float().clamp(min=1); fv = torch.bincount(Ct.flatten(), minlength=NI).float().clamp(min=1)
nreal = int(real.sum()); pool_t = torch.tensor(I[fit].ravel(), dtype=torch.long, device=dev)
for ep in range(a.epochs):
    if a.resample and a.warm and ep > 0:
        npse = N - nreal; rcn = pool_t[torch.randint(0, len(pool_t), (npse, 10), device=dev)]
        posn = Lt[nreal:]; rcn[torch.arange(npse, device=dev), posn] = Ct[nreal:][torch.arange(npse, device=dev), posn]
        Ct = torch.cat([Ct[:nreal], rcn])
    t0 = time.time(); perm = torch.randperm(N, device=dev); tl = 0
    for s in range(0, N, a.bs):
        idx = perm[s:s+a.bs]; u = Ut[idx]; c = Ct[idx]; y = Lt[idx]; r = Rt[idx]
        sc = score(u, c, RF[idx])
        nu_ = nb[u] + ((Uu[u].pow(2) * F.softplus(gu)).sum(-1) if a.usq else 0)
        null = torch.where(r, nu_, torch.full_like(nb[u], -30.))
        lo = torch.cat([sc, null[:,None]], 1)
        if a.loss == "bce":
            yy = torch.zeros_like(sc); m1 = y < 10; yy[m1.nonzero().squeeze(1), y[m1]] = 1
            loss = F.binary_cross_entropy_with_logits(sc - nb[u][:, None], yy)
        else: loss = F.cross_entropy(lo, y)
        if a.regmode == "occ": reg = a.l2u * Uu[u].pow(2).sum(1).mean() + a.l2v * V[c].pow(2).sum(-1).mean() + a.l2b * bi[c].pow(2).mean()
        elif a.regmode == "nu":
            wu = fu[u].pow(a.nu - 1); wv = fv[c].pow(a.nu - 1)
            reg = (a.l2u * (Uu[u].pow(2).sum(1) * wu).sum() + a.l2v * (V[c].pow(2).sum(-1) * wv).sum() + a.l2b * (bi[c].pow(2) * wv).sum()) / len(idx)
        else: reg = (a.l2u * (Uu[u].pow(2).sum(1) / fu[u]).sum() + a.l2v * (V[c].pow(2).sum(-1) / fv[c]).sum() + a.l2b * (bi[c].pow(2) / fv[c]).sum()) / len(idx)
        if a.bce:
            yy = torch.zeros_like(sc); m1 = y < 10; yy[m1.nonzero().squeeze(1), y[m1]] = 1
            loss = loss + a.bce * F.binary_cross_entropy_with_logits(sc, yy)
        if a.l2nb: reg = reg + a.l2nb * (nb[u] ** 2 * r).sum() / len(idx)
        if a.l2n: reg = reg + a.l2n * ((nb[u] - nb.mean().detach())**2 * r).sum() / len(idx)
        if a.anchor: reg = reg + a.anchor * (V[c] - V0[c]).pow(2).sum(-1).mean()
        opt.zero_grad(); (loss+reg).backward(); opt.step(); tl += loss.item()*len(idx)
    print(f"ep {ep} loss {tl/N:.4f} {time.time()-t0:.0f}s", flush=True)
    if a.snap >= 0 and ep + 1 == a.snap:
        for g in opt.param_groups: g["lr"] = a.lr2
    if a.snap >= 0 and ep >= a.snap:
        snaps.append(dict(V=V.detach().cpu().clone(), U=Uu.detach().cpu().clone(), bi=bi.detach().cpu().clone(), nb=nb.detach().cpu().clone()))
        if not a.final: evaluate()
    elif not a.final and (ep % 2 == 1 or ep == a.epochs-1): evaluate()
if a.sgld:
    # preconditioned SGLD from the MAP point; Gaussian per-dimension priors fitted (empirical Bayes) to MAP factors
    e_ = dict(np.load("eval.npz")) if a.final else None
    tgt_u = torch.tensor(e_["e_user"] if a.final else eu[te]).to(dev)
    tgt_c = torch.tensor(e_["r_item"].reshape(-1,10) if a.final else I[te], dtype=torch.long).to(dev)
    params = [V, Uu, bi, nb]
    with torch.no_grad():
        pv = [V.var(0, keepdim=True)*a.pscale, Uu.var(0, keepdim=True)*a.pscale, bi.var()*a.pscale, nb.var()]
        pm = [V.mean(0, keepdim=True), Uu.mean(0, keepdim=True), bi.mean(), nb.mean()]
    Gs = [torch.zeros_like(x) for x in params]; acc = 0; nacc = 0
    for ep2 in range(a.sgld):
        if a.resample and a.warm:
            npse = N - nreal; rcn = pool_t[torch.randint(0, len(pool_t), (npse, 10), device=dev)]
            posn = Lt[nreal:]; ar = torch.arange(npse, device=dev); rcn[ar, posn] = Ct[nreal:][ar, posn]; Ct = torch.cat([Ct[:nreal], rcn])
        perm = torch.randperm(N, device=dev)
        for s0 in range(0, N, a.bs):
            idx = perm[s0:s0+a.bs]; u = Ut[idx]; c = Ct[idx]; y = Lt[idx]; r = Rt[idx]
            sc = score(u, c, RF[idx]); null = torch.where(r, nb[u], torch.full_like(nb[u], -30.))
            nll = F.cross_entropy(torch.cat([sc, null[:,None]], 1), y, reduction="sum") * (N / len(idx))
            prior = sum(((x - m)**2 / (2*v)).sum() for x, m, v in zip(params, pm, pv))
            for x in params: x.grad = None
            (nll + prior).backward()
            with torch.no_grad():
                for x, G in zip(params, Gs):
                    g = x.grad
                    G.mul_(0.99).add_(0.01 * g * g)
                    P = 1.0 / (G.sqrt() + 1e-3)
                    x.add_(-0.5 * a.eps * P * g + torch.randn_like(x) * (a.eps * P * a.temp).sqrt())
        if ep2 >= a.burn:
            with torch.no_grad():
                pr = []
                for s1 in range(0, len(tgt_u), 50000):
                    uu = tgt_u[s1:s1+50000]; cc = tgt_c[s1:s1+50000]
                    sc = (Uu[uu].unsqueeze(1) * V[cc]).sum(-1) + bi[cc]
                    pr.append(torch.softmax(torch.cat([sc, nb[uu][:,None]], 1), 1)[:, :10])
                pr = torch.cat(pr).cpu().numpy()
            acc = acc + pr; nacc += 1
            msg = f"sgld ep {ep2}"
            if not a.final:
                S = np.zeros(I.shape, np.float32); S[te] = pr; S2 = np.zeros(I.shape, np.float32); S2[te] = acc / nacc
                msg += f" sample first {auc(C[tf].ravel(), S[tf].ravel()):.4f} | avg({nacc}) all {auc(C[te].ravel(), S2[te].ravel()):.4f} first {auc(C[tf].ravel(), S2[tf].ravel()):.4f}"
            print(msg, flush=True)
    if a.predout: np.save(a.predout, acc / nacc)
if a.fold >= 0 and a.predout:
    with torch.no_grad():
        sc_ = score(Ute[te], Ite[te], RFte[te]); pr_ = torch.softmax(torch.cat([sc_, nb[Ute[te]][:,None]], 1), 1)[:, :10].cpu().numpy()
    np.savez(a.predout, idx=te, p=pr_)
if a.save: torch.save(dict(V=V.detach().cpu(), U=Uu.detach().cpu(), bi=bi.detach().cpu(), nb=nb.detach().cpu(), gv=gv.detach().cpu(), gu=gu.detach().cpu(), vsq=a.vsq, usq=a.usq, axm=(axm.state_dict() if a.axmlp else None), d=a.d, axh=a.axmlp, repw=repw.detach().cpu(), pop_b=pop_b.detach().cpu(), pop_v=pop_v.detach().cpu(), pbin=pbin.cpu()), a.save)
if a.save and snaps: torch.save(snaps, a.save.replace(".pt", "_snaps.pt"))
