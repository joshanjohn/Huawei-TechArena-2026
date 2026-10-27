"""Choice-likelihood refinement of rank-N SVD factors (E5).

Starting point: global-component SVD item vectors V0 and user fold-ins U0 (clicks before the fit cutoff).
Optimises the 11-way event softmax over labelled events before the fit cutoff with L2 anchors to (U0, V0) and L2 on
item / no-click biases. Validated settings (VA probe): N=16, lam=1, bias L2=1, lr=0.01, 3 epochs.
"""
import numpy as np
import torch
import torch.nn.functional as F

from common import SEED
from embed_model import repeat_feats


def refine(a, train_rows, U0, V0, lam=1.0, lam_b=1.0, lr=0.01, epochs=3, bs=4096, seed=SEED, lam_u=None, aug=None, aug_w=1.0):
    """aug = (users, items) of extra clicks without impression data (e.g. pre-window history clicks): trained as a
    10-way choice between the clicked item and 9 uniformly sampled items (resampled every epoch), conditional on a click."""
    torch.manual_seed(seed)
    nU, nI = U0.shape[0], V0.shape[0]
    su = 1 / (np.abs(U0[np.abs(U0).sum(1) > 0]).mean() + 1e-9) / 4
    sv = 1 / (np.abs(V0[np.abs(V0).sum(1) > 0]).mean() + 1e-9) / 4
    U0t, V0t = torch.tensor(U0 * su, dtype=torch.float32), torch.tensor(V0 * sv, dtype=torch.float32)
    cnt, pos = repeat_feats(a["items"][train_rows], a["hist"][train_rows])
    y = a["clicked"][train_rows]
    T = dict(u=torch.tensor(a["user"][train_rows], dtype=torch.long), it=torch.tensor(a["items"][train_rows], dtype=torch.long),
             c=torch.tensor(cnt), p=torch.tensor(pos), y=torch.tensor(np.where(y.max(1) == 1, y.argmax(1) + 1, 0)))
    P = dict(U=torch.nn.Parameter(U0t.clone()), V=torch.nn.Parameter(V0t.clone()), bi=torch.nn.Parameter(torch.zeros(nI)),
             au=torch.nn.Parameter(torch.zeros(nU)), alpha=torch.nn.Parameter(torch.tensor(1.0)),
             rc=torch.nn.Parameter(torch.zeros(6)), rp=torch.nn.Parameter(torch.zeros(21)), c0=torch.nn.Parameter(torch.tensor(0.0)))
    Ua = U0t if lam_u is None else torch.zeros_like(U0t)   # user anchor: fold-in (default) or zero with weight lam_u
    lu = lam if lam_u is None else lam_u
    opt = torch.optim.Adam(P.values(), lr=lr)
    n = len(train_rows)
    if aug is not None:
        gen = torch.Generator().manual_seed(seed)
        au_u, au_i = torch.tensor(aug[0], dtype=torch.long), torch.tensor(aug[1], dtype=torch.long)
        na = len(au_u)
        nb = (n + bs - 1) // bs
        abs_ = (na + nb - 1) // nb      # spread the augmented clicks evenly over the real batches
    for _ in range(epochs):
        perm = torch.randperm(n)
        if aug is not None:
            aperm = torch.randperm(na, generator=gen)
            neg = torch.randint(0, nI, (na, 9), generator=gen)
        for j, i in enumerate(range(0, n, bs)):
            idx = perm[i:i + bs]
            b = {k: v[idx] for k, v in T.items()}
            loss = F.cross_entropy(_logits(P, b), b["y"])
            uu, ii = b["u"], b["it"].reshape(-1)
            if aug is not None:
                ai = aperm[j * abs_:(j + 1) * abs_]
                if len(ai):
                    it = torch.cat([au_i[ai, None], neg[ai]], 1)
                    z = torch.zeros_like(it)
                    ab = dict(u=au_u[ai], it=it, c=z, p=z)
                    lg = _logits(P, ab)[:, 1:]
                    loss = loss + aug_w * F.cross_entropy(lg, torch.zeros(len(ai), dtype=torch.long)) * len(ai) / len(idx)
                    uu, ii = torch.cat([uu, ab["u"]]), torch.cat([ii, it.reshape(-1)])
            uu, ii = uu.unique(), ii.unique()
            reg = (lu * ((P["U"][uu] - Ua[uu]) ** 2).sum() + lam * ((P["V"][ii] - V0t[ii]) ** 2).sum()
                   + lam_b * ((P["bi"][ii] ** 2).sum() + (P["au"][uu] ** 2).sum())) / len(idx)
            opt.zero_grad()
            (loss + reg).backward()
            opt.step()
    return {k: v.detach() for k, v in P.items()}


def _logits(P, b):
    s = P["alpha"] * (P["U"][b["u"]][:, None, :] * P["V"][b["it"]]).sum(-1) + P["bi"][b["it"]] + P["rc"][b["c"]] + P["rp"][b["p"]]
    return torch.cat([(P["au"][b["u"]] + P["c0"])[:, None], s], 1)


def score(P, a, rows):
    """Per-candidate softmax probability, utility, and event-level P(any click)."""
    cnt, pos = repeat_feats(a["items"][rows], a["hist"][rows])
    b = dict(u=torch.tensor(a["user"][rows], dtype=torch.long), it=torch.tensor(a["items"][rows], dtype=torch.long),
             c=torch.tensor(cnt), p=torch.tensor(pos))
    with torch.no_grad():
        lg = _logits(P, b)
        pr = torch.softmax(lg, 1)
    return pr[:, 1:].numpy(), lg[:, 1:].numpy(), np.repeat(1 - pr[:, :1].numpy(), 10, 1)
