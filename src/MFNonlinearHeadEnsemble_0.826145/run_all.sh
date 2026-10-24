#!/usr/bin/env zsh
# Reproduces the v9 submission (public leaderboard 0.826145). Run from a work directory containing these scripts,
# with train.csv / evaluation.csv paths given below. Needs ~16 GB RAM; an Apple-silicon GPU (MPS) is used for training.
set -e
DATA=${DATA:-..}   # folder with train.csv and evaluation.csv
python3 convert.py $DATA/train.csv train 1
python3 convert.py $DATA/evaluation.csv eval 0 train.vocab.pkl

R="--uinit 1 --warm 1 --resample 1 --lr 3e-3 --regmode nu --d 14 --nu 0.5 --l2u 0.15 --l2v 0.4 --l2b 0.5 --epochs 16"
# ---- base 1: plain binary-SVD start ("bin"), out-of-fold models + full 7-day model
for k in 0 1 2 3 4; do python3 mf.py ${=R} --world 7 --fold $k --predout oof_w7_f$k.npz --save oof_w7_f$k.pt; done
python3 mf.py ${=R} --final --save mfm_c7_s0.pt
python3 headoof2.py 7 mfm_c7_s0.pt headoof2_w7.npz                      # nested out-of-fold nonlinear head
# ---- base 2: cosine MF (second view for the stack)
for k in 0 1 2 3 4; do python3 mf.py ${=R} --cos 1 --world 7 --fold $k --predout oofcos_w7_f$k.npz --save oofcos_w7_f$k.pt; done
python3 mf.py ${=R} --cos 1 --final --save mfcos_c7.pt
COS=1 PRE=oofcos python3 headoof2.py 7 mfcos_c7.pt headoofcos_w7.npz
python3 finalhead3.py 7 mfm_c7_s0.pt submission_v6.csv                  # LightGBM stack over both views
python3 headx2.py 7 mfm_c7_s0.pt                                        # listwise head with all row features -> headx_W7.npy
python3 e2e.py --W 7 --ref mfm_c7_s0.pt --epochs 9 --lre 4e-4 --lrh 0 --headcache head_w7.pt --out e2e_W7.npy
# ---- base 3: SVD of the row/column sqrt-normalised click matrix ("both") — the strongest base
for k in 0 1 2 3 4; do python3 mf.py ${=R} --initw both --world 7 --fold $k --predout oofboth_w7_f$k.npz --save oofboth_w7_f$k.pt; done
python3 mf.py ${=R} --initw both --final --save mfboth_c7.pt
python3 headonly.py 7 oofboth mfboth_c7.pt headb_both_W7.npy
export PRE=oofboth
python3 headoof2.py 7 mfboth_c7.pt headoofboth_w7.npz
HO=headoofboth_w7.npz OUTP=stackboth_W7.npy python3 finalhead4.py 7 mfboth_c7.pt stackboth_sub.csv
OUTP=headxboth_W7.npy python3 headx2.py 7 mfboth_c7.pt
python3 e2e.py --W 7 --ref mfboth_c7.pt --epochs 9 --lre 4e-4 --lrh 0 --headcache headboth_w7.pt --out e2eboth_W7.npy
unset PRE
python3 blend.py
