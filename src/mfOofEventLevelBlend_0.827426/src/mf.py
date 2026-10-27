"""Full-likelihood softmax matrix factorisation (E7).

Data: labelled events (user, 10 candidates, choice in 0..10 with 0 = no click) and extra clicks without impression data
(user, item), trained as a 10-way choice against 9 uniformly sampled items (conditional on a click).
Model: s_ui = <U_u, V_i> + b_i ; outside option s_0 = a_u + c0 ; MAP with Gaussian priors on U, V, b, a.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F


def fit_mf(nU, nI, ev_u, ev_items, ev_y, aug_u=None, aug_i=None, D=16, lam=1.0, lam_b=1.0, lr=0.01, epochs=10, bs=8192,
           U0=None, V0=None, init_scale=0.1, seed=0, eval_fn=None, extra=None, verbose=True, neg_p=None, lam_v=None, max_norm=None, lam_occ=0.0, l1_v=0.0, l1_u=0.0, ev_ctx=None, aug_ctx=None, n_ctx=0, nu_reg=None):
    """ev_y: chosen option 0..10. lam: prior precision (per entity, summed over the whole data set) for U and V.
    neg_p: sampling distribution of the 9 alternatives for extra clicks (default uniform; should match the candidate
    generator, e.g. empirical impression frequencies)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    U = torch.nn.Parameter(torch.tensor(U0, dtype=torch.float32) if U0 is not None else torch.randn(nU, D, generator=g) * init_scale)
    V = torch.nn.Parameter(torch.tensor(V0, dtype=torch.float32) if V0 is not None else torch.randn(nI, D, generator=g) * init_scale)
    bi, au, c0 = torch.nn.Parameter(torch.zeros(nI)), torch.nn.Parameter(torch.zeros(nU)), torch.nn.Parameter(torch.tensor(0.0))
    P = dict(U=U, V=V, bi=bi, au=au, c0=c0)
    if n_ctx:   # context-dependent taste shift: user vector + T[ctx]
        P["T"] = torch.nn.Parameter(torch.zeros(n_ctx, U.shape[1]))
        ec = torch.tensor(ev_ctx, dtype=torch.long)
        ac = torch.tensor(aug_ctx, dtype=torch.long) if aug_ctx is not None else None
    ex = {}
    if extra is not None:            # optional extra per-candidate additive terms: dict name -> (table size, index array (N,10))
        for k, (n, idx) in extra.items():
            P["x_" + k] = torch.nn.Parameter(torch.zeros(n)); ex[k] = torch.tensor(idx, dtype=torch.long)
    opt = torch.optim.Adam(P.values(), lr=lr)
    eu, ei, ey = (torch.tensor(x, dtype=torch.long) for x in (ev_u, ev_items, ev_y))
    n = len(eu)
    na = 0 if aug_u is None else len(aug_u)
    if nu_reg is not None:   # per-occurrence L2 weighted by freq^(nu-1): total penalty per entity ~ freq^nu
        l2u, l2v, l2b, nu = nu_reg
        fu = np.bincount(ev_u, minlength=nU) + (np.bincount(aug_u, minlength=nU) if na else 0)
        fv = np.bincount(np.asarray(ev_items).ravel(), minlength=nI) + (np.bincount(aug_i, minlength=nI) if na else 0)
        wu_t = torch.tensor(np.maximum(fu, 1) ** (nu - 1), dtype=torch.float32)
        wv_t = torch.tensor(np.maximum(fv, 1) ** (nu - 1), dtype=torch.float32)
    if na:
        auu, aui = torch.tensor(aug_u, dtype=torch.long), torch.tensor(aug_i, dtype=torch.long)
    nb = (n + bs - 1) // bs
    abs_ = (na + nb - 1) // nb if na else 0
    N = n + na
    hist = []
    for ep in range(epochs):
        t0 = time.time()
        perm = torch.randperm(n, generator=g)
        if na:
            aperm = torch.randperm(na, generator=g)
            neg = (torch.randint(0, nI, (na, 9), generator=g) if neg_p is None else
                   torch.multinomial(torch.tensor(neg_p, dtype=torch.float32), na * 9, replacement=True, generator=g).view(na, 9))
        tot = 0.0
        for j in range(nb):
            idx = perm[j * bs:(j + 1) * bs]
            u, it = eu[idx], ei[idx]
            uv = U[u] + P["T"][ec[idx]] if n_ctx else U[u]
            s = (uv[:, None, :] * V[it]).sum(-1) + bi[it]
            for k, t in ex.items():
                s = s + P["x_" + k][t[idx]]
            lg = torch.cat([(au[u] + c0)[:, None], s], 1)
            loss = F.cross_entropy(lg, ey[idx], reduction="sum")
            m = len(idx)
            if na:
                ai = aperm[j * abs_:(j + 1) * abs_]
                if len(ai):
                    it2 = torch.cat([aui[ai, None], neg[ai]], 1)
                    uv2 = U[auu[ai]] + P["T"][ac[ai]] if n_ctx else U[auu[ai]]
                    s2 = (uv2[:, None, :] * V[it2]).sum(-1) + bi[it2]
                    loss = loss + F.cross_entropy(s2, torch.zeros(len(ai), dtype=torch.long), reduction="sum")
                    m += len(ai)
            # MAP prior: full-data penalty spread over the batches in proportion to batch size
            if lam_occ:   # extra per-occurrence (frequency-weighted, ALS-WR style) penalty on the rows used in this batch
                ub = u if not na or not len(ai) else torch.cat([u, auu[ai]])
                ib = it.reshape(-1) if not na or not len(ai) else torch.cat([it.reshape(-1), it2.reshape(-1)])
                loss = loss + lam_occ * ((U[ub] ** 2).sum() + (V[ib] ** 2).sum() / 10)
            if l1_v or l1_u:   # L1 breaks the rotation symmetry and favours a sparse (category-like) basis
                loss = loss + (l1_v * V.abs().sum() + l1_u * U.abs().sum()) * m / N
            reg = (lam * (U ** 2).sum() + (lam if lam_v is None else lam_v) * (V ** 2).sum() + lam_b * ((bi ** 2).sum() + (au ** 2).sum())) * m / N
            opt.zero_grad()
            ((loss + reg) / m).backward()
            opt.step()
            if max_norm is not None:     # keep rarely-updated rows from drifting to huge norms (Adam on sparse rows)
                with torch.no_grad():
                    for T_ in (U, V):
                        T_.mul_(torch.clamp(max_norm / (T_.norm(dim=1, keepdim=True) + 1e-9), max=1.0))
            tot += loss.item()
        msg = f"ep{ep + 1} nll={tot / N:.4f} {time.time() - t0:.0f}s"
        if eval_fn is not None:
            r = eval_fn(P); hist.append(r); msg += f" {r}"
        if verbose:
            print(msg, flush=True)
    return {k: v.detach() for k, v in P.items()}, hist


def mf_scores(P, users, items, extra=None, ctx=None):
    """extra: dict name -> index array (N,10) for the additive terms used in training; ctx: context ids (N,)."""
    with torch.no_grad():
        u, it = torch.tensor(users, dtype=torch.long), torch.tensor(items, dtype=torch.long)
        uv = P["U"][u] + P["T"][torch.tensor(ctx, dtype=torch.long)] if ctx is not None and "T" in P else P["U"][u]
        s = (uv[:, None, :] * P["V"][it]).sum(-1) + P["bi"][it]
        for k, idx in (extra or {}).items():
            s = s + P["x_" + k][torch.tensor(idx, dtype=torch.long)]
        lg = torch.cat([(P["au"][u] + P["c0"])[:, None], s], 1)
        pr = torch.softmax(lg, 1)
    return pr[:, 1:].numpy(), s.numpy(), (1 - pr[:, 0]).numpy()


def _bags(query_users, query_ts, clog_u, clog_i, clog_ts):
    """CSR (offsets, items, counts) of each query's distinct clicked items with click ts < query ts (point-in-time)."""
    import polars as pl
    q = pl.DataFrame({"user": query_users, "ts": query_ts}).with_columns(pl.int_range(pl.len()).alias("r"))
    c = pl.DataFrame({"user": clog_u, "item": clog_i, "cts": clog_ts})
    j = (q.join(c, on="user").filter(pl.col("cts") < pl.col("ts")).select("r", "item").unique().sort("r", "item"))
    cnt = np.bincount(j["r"].to_numpy(), minlength=q.height)
    offs = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return offs.astype(np.int64), j["item"].to_numpy().astype(np.int64), cnt.astype(np.int64)


def _gather(bag, rows):
    offs, items, cnt = bag
    lens = cnt[rows]
    starts = offs[rows]
    tot = int(lens.sum())
    sel = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(tot)
    w = np.repeat(1 / np.sqrt(lens + 1.0), lens).astype(np.float32)
    o = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    return torch.from_numpy(items[sel]), torch.from_numpy(o), torch.from_numpy(w)


def fit_mfpp(nU, nI, ev_u, ev_items, ev_y, ev_bag, aug_u, aug_i, aug_bag, D=16, lam=1.0, lam_y=1.0, lr=0.005, epochs=10,
             bs=8192, U0=None, V0=None, seed=0, neg_p=None, max_norm=2.5, eval_fn=None, verbose=True, no_u=False, Y0=None):
    """SVD++-style MF: user vector = U_u + sum_{j clicked before t} Y_j / sqrt(n+1), bags strictly point-in-time."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    U = torch.nn.Parameter(torch.tensor(U0, dtype=torch.float32))
    V = torch.nn.Parameter(torch.tensor(V0, dtype=torch.float32))
    Y = torch.nn.Parameter(torch.zeros(nI, D) if Y0 is None else torch.tensor(Y0, dtype=torch.float32))
    bi, au, c0 = torch.nn.Parameter(torch.zeros(nI)), torch.nn.Parameter(torch.zeros(nU)), torch.nn.Parameter(torch.tensor(0.0))
    P = dict(U=U, V=V, Y=Y, bi=bi, au=au, c0=c0)
    if no_u:   # asymmetric (item-based) model: user = point-in-time sum of Y over clicked items only
        with torch.no_grad():
            U.zero_()
        U.requires_grad_(False)
    opt = torch.optim.Adam([p for p in P.values() if p.requires_grad], lr=lr)
    eu, ei, ey = (torch.tensor(x, dtype=torch.long) for x in (ev_u, ev_items, ev_y))
    auu, aui = torch.tensor(aug_u, dtype=torch.long), torch.tensor(aug_i, dtype=torch.long)
    n, na = len(eu), len(auu)
    nb = (n + bs - 1) // bs
    abs_ = (na + nb - 1) // nb
    N = n + na
    pw = torch.tensor(neg_p, dtype=torch.float32) if neg_p is not None else None
    for ep in range(epochs):
        t0 = time.time()
        perm = torch.randperm(n, generator=g)
        aperm = torch.randperm(na, generator=g)
        neg = (torch.randint(0, nI, (na, 9), generator=g) if pw is None else
               torch.multinomial(pw, na * 9, replacement=True, generator=g).view(na, 9))
        tot = 0.0
        for j in range(nb):
            idx = perm[j * bs:(j + 1) * bs]
            u, it = eu[idx], ei[idx]
            bi_, bo, bw = _gather(ev_bag, idx.numpy())
            ue = U[u] + F.embedding_bag(bi_, Y, bo, mode="sum", per_sample_weights=bw)
            s = (ue[:, None, :] * V[it]).sum(-1) + bi[it]
            lg = torch.cat([(au[u] + c0)[:, None], s], 1)
            loss = F.cross_entropy(lg, ey[idx], reduction="sum")
            m = len(idx)
            ai = aperm[j * abs_:(j + 1) * abs_]
            if len(ai):
                it2 = torch.cat([aui[ai, None], neg[ai]], 1)
                bi2, bo2, bw2 = _gather(aug_bag, ai.numpy())
                ue2 = U[auu[ai]] + F.embedding_bag(bi2, Y, bo2, mode="sum", per_sample_weights=bw2)
                s2 = (ue2[:, None, :] * V[it2]).sum(-1) + bi[it2]
                loss = loss + F.cross_entropy(s2, torch.zeros(len(ai), dtype=torch.long), reduction="sum")
                m += len(ai)
            reg = (lam * ((U ** 2).sum() + (V ** 2).sum()) + lam_y * (Y ** 2).sum() + (bi ** 2).sum() + (au ** 2).sum()) * m / N
            opt.zero_grad()
            ((loss + reg) / m).backward()
            opt.step()
            if max_norm is not None:
                with torch.no_grad():
                    for T_ in (U, V, Y):
                        T_.mul_(torch.clamp(max_norm / (T_.norm(dim=1, keepdim=True) + 1e-9), max=1.0))
            tot += loss.item()
        msg = f"ep{ep + 1} nll={tot / N:.4f} {time.time() - t0:.0f}s"
        if eval_fn is not None:
            msg += f" {eval_fn(P)}"
        if verbose:
            print(msg, flush=True)
    return {k: v.detach() for k, v in P.items()}


def mfpp_scores(P, users, items, bag):
    with torch.no_grad():
        u, it = torch.tensor(users, dtype=torch.long), torch.tensor(items, dtype=torch.long)
        b, o, w = _gather(bag, np.arange(len(users)))
        ue = P["U"][u] + F.embedding_bag(b, P["Y"], o, mode="sum", per_sample_weights=w)
        s = (ue[:, None, :] * P["V"][it]).sum(-1) + P["bi"][it]
        pr = torch.softmax(torch.cat([(P["au"][u] + P["c0"])[:, None], s], 1), 1)
    return pr[:, 1:].numpy(), s.numpy(), (1 - pr[:, 0]).numpy()


def sgld_average(P, nU, nI, ev_u, ev_items, ev_y, aug_u, aug_i, score_fn, lam=1.0, lam_b=1.0, eps=1e-4, steps=200,
                 burn=50, every=10, bs=8192, neg_p=None, seed=0, temp=1.0, max_norm=None, verbose=True):
    """Posterior-predictive averaging by stochastic-gradient Langevin dynamics started from the MAP solution P.
    Each step: theta <- theta - eps/2 * grad(-log posterior, minibatch estimate) + N(0, eps * temp).
    score_fn(params) -> predictions; returns the average over the retained samples."""
    g = torch.Generator().manual_seed(seed + 1000)
    Q = {k: torch.nn.Parameter(v.clone()) for k, v in P.items()}
    eu, ei, ey = (torch.tensor(x, dtype=torch.long) for x in (ev_u, ev_items, ev_y))
    auu, aui = torch.tensor(aug_u, dtype=torch.long), torch.tensor(aug_i, dtype=torch.long)
    n, na = len(eu), len(auu)
    N = n + na
    frac = bs / n
    ab = int(round(na * frac))
    pw = torch.tensor(neg_p, dtype=torch.float32) if neg_p is not None else None
    acc, cnt = None, 0
    for t in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g)
        ai = torch.randint(0, na, (ab,), generator=g)
        neg = (torch.randint(0, nI, (ab, 9), generator=g) if pw is None else
               torch.multinomial(pw, ab * 9, replacement=True, generator=g).view(ab, 9))
        u, it = eu[idx], ei[idx]
        s = (Q["U"][u][:, None, :] * Q["V"][it]).sum(-1) + Q["bi"][it]
        lg = torch.cat([(Q["au"][u] + Q["c0"])[:, None], s], 1)
        loss = F.cross_entropy(lg, ey[idx], reduction="sum")
        it2 = torch.cat([aui[ai, None], neg], 1)
        s2 = (Q["U"][auu[ai]][:, None, :] * Q["V"][it2]).sum(-1) + Q["bi"][it2]
        loss = loss + F.cross_entropy(s2, torch.zeros(ab, dtype=torch.long), reduction="sum")
        nlp = loss / frac + lam * ((Q["U"] ** 2).sum() + (Q["V"] ** 2).sum()) + lam_b * ((Q["bi"] ** 2).sum() + (Q["au"] ** 2).sum())
        for q in Q.values():
            q.grad = None
        nlp.backward()
        with torch.no_grad():
            for k, q in Q.items():
                q.add_(-0.5 * eps * q.grad + torch.randn(q.shape, generator=g) * np.sqrt(eps * temp))
            if max_norm is not None:
                for k in ("U", "V"):
                    Q[k].mul_(torch.clamp(max_norm / (Q[k].norm(dim=1, keepdim=True) + 1e-9), max=1.0))
        if t >= burn and (t - burn) % every == 0:
            p = score_fn({k: v.detach() for k, v in Q.items()})
            acc = p if acc is None else acc + p
            cnt += 1
            if verbose and cnt % 5 == 0:
                print(f"  sgld step {t} samples {cnt}", flush=True)
    return acc / cnt
