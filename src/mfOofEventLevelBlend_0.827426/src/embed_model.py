"""E3: event-level choice model with learned user/item embeddings (torch).

Each event = choice among its 10 candidates plus an outside "no click" option:
  s_i  = <u, q_i> + b_i + repeat(i)            candidate utility
  s_0  = a_user + w . u + c_tb                 no-click utility
  u    = p_user + attention-free weighted pool of the user's history item embeddings
Loss: softmax cross-entropy over the 11 options. Row prediction = softmax probability of that candidate.

Training data for split cutoff C: all labelled events with ts < C. Early stopping on the last day before C (model fit
on earlier days), then a refit on all events < C for the chosen number of epochs. Holdout = split.holdout_events.
"""
import argparse
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from common import ARTIFACTS, DAY, INTERIM, ROOT, SEED
from tracking import log_run
from validation import SPLITS, event_metrics, make_split

H = 20


def build_arrays():
    """Dense per-event arrays for all events (train + eval), cached in data/interim/arrays.npz."""
    path = INTERIM / "arrays.npz"
    if path.exists():
        return dict(np.load(path))
    ev = pl.read_parquet(INTERIM / "enc_events.parquet").sort("event_idx")
    ca = pl.read_parquet(INTERIM / "enc_cands.parquet", columns=["event_idx", "item", "clicked"]).sort("event_idx", "item")
    n_items = int(ca["item"].max()) + 1
    N = ev.height
    items = ca["item"].to_numpy().reshape(N, 10).astype(np.int32)
    clicked = ca["clicked"].fill_null(-1).to_numpy().reshape(N, 10).astype(np.int8)
    hist = np.full((N, H), n_items, dtype=np.int32)       # right-aligned: column H-1 = most recent click
    hage = np.zeros((N, H), dtype=np.float32)
    hi, ht, ts = ev["hist_items"].to_list(), ev["hist_ts"].to_list(), ev["ts"].to_numpy()
    for r in range(N):
        L = len(hi[r])
        if L:
            hist[r, H - L:] = hi[r]
            hage[r, H - L:] = (ts[r] - np.asarray(ht[r])) / DAY
    a = dict(items=items, clicked=clicked, hist=hist, hage=hage, user=ev["user"].to_numpy().astype(np.int32),
             ts=ts, is_eval=ev["is_eval"].to_numpy(), event_idx=ev["event_idx"].to_numpy(),
             n_items=np.array(n_items), n_users=np.array(int(ev["user"].max()) + 1))
    np.savez(path, **a)
    return a


def repeat_feats(items, hist):
    """Per candidate: count of the item in history (0..5) and 1-based position from the end of its last occurrence (0 = absent)."""
    eq = items[:, :, None] == hist[:, None, :]                     # (N,10,H)
    cnt = np.minimum(eq.sum(-1), 5).astype(np.int64)
    # last occurrence index (0..H-1) -> position from end 1..H
    last = H - 1 - np.argmax(eq[:, :, ::-1], -1)
    pos = np.where(eq.any(-1), H - last, 0).astype(np.int64)
    return cnt, pos


class ChoiceModel(nn.Module):
    def __init__(self, n_users, n_items, d):
        super().__init__()
        self.P = nn.Embedding(n_users, d)
        self.Hin = nn.Embedding(n_items + 1, d, padding_idx=n_items)
        self.Q = nn.Embedding(n_items, d)
        self.bi = nn.Embedding(n_items, 1)
        self.a = nn.Embedding(n_users, 1)
        self.pos_w = nn.Parameter(torch.zeros(H))
        self.age_decay = nn.Parameter(torch.tensor(0.0))
        self.rep_cnt = nn.Embedding(6, 1)
        self.rep_pos = nn.Embedding(H + 1, 1)
        self.w0 = nn.Linear(d, 1)
        self.tb = nn.Embedding(4, 1)
        for e in (self.P, self.Hin, self.Q):
            nn.init.normal_(e.weight, 0, 0.01)
        for e in (self.bi, self.a, self.rep_cnt, self.rep_pos, self.tb):
            nn.init.zeros_(e.weight)
        self.n_items = n_items

    def user_vec(self, user, hist, hage):
        mask = (hist != self.n_items).float()
        w = torch.exp(self.pos_w)[None, :] * torch.exp(-F.softplus(self.age_decay) * hage) * mask
        hv = (w[..., None] * self.Hin(hist)).sum(1) / (w.sum(1, keepdim=True) + 1e-6)
        return self.P(user) + hv

    def forward(self, user, items, hist, hage, cnt, pos, tb):
        u = self.user_vec(user, hist, hage)
        q = self.Q(items)
        s = (u[:, None, :] * q).sum(-1) + self.bi(items)[..., 0] + self.rep_cnt(cnt)[..., 0] + self.rep_pos(pos)[..., 0]
        s0 = self.a(user)[:, 0] + self.w0(u)[:, 0] + self.tb(tb)[:, 0]
        return torch.cat([s0[:, None], s], 1), (u, q)


def tensors(a, rows, cnt, pos):
    tb = ((a["ts"][rows] // 3600) % 24 // 6).astype(np.int64)
    y = a["clicked"][rows]
    lab = np.where(y.max(1) == 1, y.argmax(1) + 1, 0)  # 0 = no click
    return dict(user=torch.from_numpy(a["user"][rows].astype(np.int64)), items=torch.from_numpy(a["items"][rows].astype(np.int64)),
                hist=torch.from_numpy(a["hist"][rows].astype(np.int64)), hage=torch.from_numpy(a["hage"][rows]),
                cnt=torch.from_numpy(cnt[rows]), pos=torch.from_numpy(pos[rows]), tb=torch.from_numpy(tb),
                y=torch.from_numpy(lab.astype(np.int64)))


def predict(model, T, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(T["y"]), bs):
            b = {k: v[i:i + bs] for k, v in T.items()}
            logits, _ = model(b["user"], b["items"], b["hist"], b["hage"], b["cnt"], b["pos"], b["tb"])
            out.append(torch.softmax(logits, 1)[:, 1:].numpy())
    return np.concatenate(out)


def fit(a, rows, cfg, n_epochs, val=None, log_prefix=""):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    cnt, pos = repeat_feats(a["items"], a["hist"])
    T = tensors(a, rows, cnt, pos)
    V = tensors(a, val, cnt, pos) if val is not None else None
    model = ChoiceModel(int(a["n_users"]), int(a["n_items"]), cfg["dim"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n, bs, lam = len(rows), cfg["batch_size"], cfg["l2"]
    hist_ = []
    best = (-1, None, 0)
    for ep in range(n_epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        t0 = time.time()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = {k: v[idx] for k, v in T.items()}
            logits, (u, q) = model(b["user"], b["items"], b["hist"], b["hage"], b["cnt"], b["pos"], b["tb"])
            loss = F.cross_entropy(logits, b["y"])
            reg = lam * ((u ** 2).sum(1).mean() + (q ** 2).sum(-1).mean())
            opt.zero_grad()
            (loss + reg).backward()
            opt.step()
            tot += loss.item() * len(idx)
        msg = f"{log_prefix} ep{ep + 1} loss={tot / n:.4f} ({time.time() - t0:.0f}s)"
        if V is not None:
            p = predict(model, V)
            y = a["clicked"][val]
            m = event_metrics(np.repeat(val, 10), y.ravel(), p.ravel(), n_boot=0)
            msg += f" val auc={m['auc']:.4f} event={m['event_auc']:.4f} within={m['within_auc']:.4f}"
            hist_.append(m["auc"])
            if m["auc"] > best[0]:
                best = (m["auc"], {k: v.clone() for k, v in model.state_dict().items()}, ep + 1)
            elif ep + 1 - best[2] >= cfg["patience"]:
                print(msg, flush=True)
                break
        print(msg, flush=True)
    return model, best, hist_, (cnt, pos)


def run(split_name, cfg, exp):
    a = build_arrays()
    ev = pl.read_parquet(INTERIM / "enc_events.parquet", columns=["event_idx", "user", "ts", "is_eval"])
    sp = make_split(ev, split_name)
    C = sp.cutoff
    # arrays are indexed by event_idx (sorted)
    assert (a["event_idx"] == np.arange(len(a["event_idx"]))).all()
    lab = np.where(~a["is_eval"] & (a["ts"] < C))[0]
    inner_tr, inner_va = lab[a["ts"][lab] < C - DAY], lab[a["ts"][lab] >= C - DAY]
    hold = np.sort(sp.holdout_events.to_numpy())
    t0 = time.time()
    _, best, curve, _ = fit(a, inner_tr, cfg, cfg["max_epochs"], val=inner_va, log_prefix=f"[{split_name} inner]")
    n_ep = best[2]
    model, _, _, (cnt, pos) = fit(a, lab, cfg, n_ep, log_prefix=f"[{split_name} refit]")
    res = {"inner_best_auc": best[0], "epochs": n_ep, "inner_curve": curve}
    out = ARTIFACTS / exp
    out.mkdir(parents=True, exist_ok=True)
    if split_name != "FINAL":
        p = predict(model, tensors(a, hold, cnt, pos))
        y = a["clicked"][hold]
        res["holdout"] = event_metrics(np.repeat(hold, 10), y.ravel(), p.ravel())
        h = res["holdout"]
        print(f"{exp} {split_name}: AUC={h['auc']:.4f} CI={h['auc_ci95'][0]:.4f}-{h['auc_ci95'][1]:.4f} "
              f"event={h['event_auc']:.4f} within={h['within_auc']:.4f} epochs={n_ep}")
    else:
        p = predict(model, tensors(a, hold, cnt, pos))
    pl.DataFrame({"event_idx": np.repeat(hold, 10), "item": a["items"][hold].ravel(), "pred": p.ravel()}) \
        .write_parquet(out / f"holdout_pred_{split_name}.parquet")
    torch.save(model.state_dict(), out / f"model_{split_name}.pt")
    res["runtime_s"] = round(time.time() - t0, 1)
    log_run(exp, {"split": split_name, "config": cfg, **res})
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", nargs="+", default=["VA"])
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    torch.set_num_threads(10)
    for s in args.splits:
        run(s, cfg, args.exp)
