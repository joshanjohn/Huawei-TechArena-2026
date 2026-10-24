# Final v9 blend (leaderboard 0.826145). Run in the work directory after run_all.sh has produced the component files.
#   v7 = 0.5 * stack(bin + cosine bases) + 0.5 * listwise head (bin base)
#   v8 = 0.75 * v7 + 0.25 * frozen-head refit (bin base)
#   v9 = 0.35 * v8 + 0.65 * mean(stack, listwise head, refit, head) on the both-normalised base
import numpy as np, pandas as pd
L = lambda f: np.load(f).ravel()
rowids = open("eval.rowids.txt").read().split("\n")
stack_v6 = pd.read_csv("submission_v6.csv", dtype={"rowid": str}).predicted_probability.values   # written by finalhead3.py 7
v7 = 0.5 * stack_v6 + 0.5 * L("headx_W7.npy")
v8 = 0.75 * v7 + 0.25 * L("e2e_W7.npy")
both = (L("stackboth_W7.npy") + L("headxboth_W7.npy") + L("e2eboth_W7.npy") + L("headb_both_W7.npy")) / 4
p = 0.35 * v8 + 0.65 * both
assert len(p) == len(rowids) == 529390 and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
with open("submission.csv", "w") as f:
    f.write("rowid,predicted_probability\n")
    for r, v in zip(rowids, p): f.write(f"{r},{v:.8f}\n")
print("wrote submission.csv", p.mean())
