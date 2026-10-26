import os
import numpy as np
import pandas as pd
from collections import defaultdict
from commonConfig import (
    projectRoot,
    trainDict,
    evalDict,
)

def evaluateBase1DominantEnsemble():
    print("=================================================================")
    print("Evaluating Base 1 Dominant Ensemble + Calibrated Markov Booster")
    print("=================================================================")
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    L = lambda f: np.load(f).ravel()
    
    # Base 1 components
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = L(os.path.join(mfDir, "headx_W7.npy"))
    e2eW7 = L(os.path.join(mfDir, "e2e_W7.npy"))
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    h1Test = np.load(os.path.join(mfDir, "headoof2_w7.npz"))["test"].ravel()
    
    # Base 3 components
    headbBothW7 = L(os.path.join(mfDir, "headb_both_W7.npy"))
    stackBothW7 = L(os.path.join(mfDir, "stackboth_W7.npy"))
    headxBothW7 = L(os.path.join(mfDir, "headxboth_W7.npy"))
    e2eBothW7 = L(os.path.join(mfDir, "e2eboth_W7.npy"))
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    
    # Original V9 (35% v8 + 65% both)
    v9 = 0.35 * v8 + 0.65 * bothBase
    
    # Base 1 boosted blends
    blend50 = 0.50 * v8 + 0.50 * bothBase
    blend60 = 0.60 * v8 + 0.40 * bothBase
    blendWithHead = 0.50 * v8 + 0.35 * bothBase + 0.15 * h1Test
    
    print(f"Original V9:       mean={v9.mean():.6f}, std={v9.std():.6f}")
    print(f"50/50 Blend:       mean={blend50.mean():.6f}, std={blend50.std():.6f}")
    print(f"60/40 Blend:       mean={blend60.mean():.6f}, std={blend60.std():.6f}")
    print(f"Blend with H1:     mean={blendWithHead.mean():.6f}, std={blendWithHead.std():.6f}")
    print(f"Corr(V9, BlendWithHead): {np.corrcoef(v9, blendWithHead)[0, 1]:.5f}")

if __name__ == "__main__":
    evaluateBase1DominantEnsemble()
