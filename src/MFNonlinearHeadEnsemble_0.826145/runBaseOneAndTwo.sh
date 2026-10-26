#!/usr/bin/env zsh
set -e

PY="../.venv/bin/python"
R="--uinit 1 --warm 1 --resample 1 --lr 3e-3 --regmode nu --d 14 --nu 0.5 --l2u 0.15 --l2v 0.4 --l2b 0.5 --epochs 16"

echo "=== [1/6] Running headoof2 on Base 1 (bin) ==="
$PY headoof2.py 7 mfm_c7_s0.pt headoof2_w7.npz

echo "=== [2/6] Training Base 2 (cosine MF) 5 Folds + Final ==="
for k in 0 1 2 3 4; do
    $PY mf.py ${=R} --cos 1 --world 7 --fold $k --predout oofcos_w7_f$k.npz --save oofcos_w7_f$k.pt
done
$PY mf.py ${=R} --cos 1 --final --save mfcos_c7.pt

echo "=== [3/6] Running headoof2 on Base 2 (cosine) ==="
COS=1 PRE=oofcos $PY headoof2.py 7 mfcos_c7.pt headoofcos_w7.npz

echo "=== [4/6] Running finalhead3 (LightGBM stack over bin and cosine bases) ==="
$PY finalhead3.py 7 mfm_c7_s0.pt submission_v6.csv

echo "=== [5/6] Running headx2 on Base 1 ==="
$PY headx2.py 7 mfm_c7_s0.pt

echo "=== [6/6] Running e2e embedding fine-tuning on Base 1 ==="
$PY e2e.py --W 7 --ref mfm_c7_s0.pt --epochs 9 --lre 4e-4 --lrh 0 --headcache head_w7.pt --out e2e_W7.npy

echo "=== Base 1 and Base 2 complete! ==="
