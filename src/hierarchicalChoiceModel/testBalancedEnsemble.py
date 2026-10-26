import os
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from commonConfig import (
    projectRoot,
    trainDict,
    evalDict,
    evalRowIdsPath,
)

def evaluateBalancedEnsemble():
    print("=================================================================")
    print("Evaluating Balanced Multi-Base (50/40/10) + Selective Markov Boost")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    L = lambda f: np.load(f).ravel()
    
    # 1. Base 1 Representation (V8)
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = L(os.path.join(mfDir, "headx_W7.npy"))
    e2eW7 = L(os.path.join(mfDir, "e2e_W7.npy"))
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    
    # 2. Base 3 Representation (Both)
    headbBothW7 = L(os.path.join(mfDir, "headb_both_W7.npy"))
    stackBothW7 = L(os.path.join(mfDir, "stackboth_W7.npy"))
    headxBothW7 = L(os.path.join(mfDir, "headxboth_W7.npy"))
    e2eBothW7 = L(os.path.join(mfDir, "e2eboth_W7.npy"))
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    
    # 3. Base 2 Cosine Representation
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    
    # Balanced Tri-Base: 50% Base 1 + 40% Base 3 + 10% Base 2
    balancedBase = 0.50 * v8 + 0.40 * bothBase + 0.10 * h2Test
    championV9 = 0.35 * v8 + 0.65 * bothBase
    
    print(f"Original V9:   mean={championV9.mean():.6f}, std={championV9.std():.6f}")
    print(f"Balanced Base: mean={balancedBase.mean():.6f}, std={balancedBase.std():.6f}")
    
    # 4. Extract Transitions (1-step + 2-step skip)
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for dataset in [trainDict, evalDict]:
        hLens = dataset["e_hlen"]
        hItems = dataset["e_hitem"]
        for e in range(len(hLens)):
            length = hLens[e]
            if length >= 2:
                seq = hItems[e, :length]
                for a, b in zip(seq[:-1], seq[1:]):
                    trans1[(a, b)] += 1
                    itemOutDegrees[a] += 1
                if length >= 3:
                    for a, c in zip(seq[:-2], seq[2:]):
                        trans2[(a, c)] += 1
                        
    # 5. Compute Selective Transition Boost on Non-Repeat Candidates
    evalLens = evalDict["e_hlen"]
    evalItems = evalDict["e_hitem"]
    evalCands = evalDict["r_item"].reshape(-1, 10)
    
    m = evalItems >= 0
    inh = ((evalCands[:, :, None] == np.where(m, evalItems, -1)[:, None, :]).sum(2) > 0)
    
    numEvents = len(evalLens)
    transitionScores = np.zeros((numEvents, 10), dtype=np.float32)
    alpha = 5.0
    decayGamma = 0.70
    maxLookback = 5
    
    for e in range(numEvents):
        length = evalLens[e]
        if length > 0:
            for lookback in range(min(maxLookback, length)):
                histItem = evalItems[e, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                rw = decayGamma ** lookback
                
                for c in range(10):
                    if not inh[e, c]:
                        cand = evalCands[e, c]
                        c1 = trans1.get((histItem, cand), 0)
                        c2 = trans2.get((histItem, cand), 0)
                        if c1 > 0 or c2 > 0:
                            score = rw * ((float(c1) + 0.6 * float(c2)) / denominator)
                            transitionScores[e, c] += score
                            
    flatTrans = transitionScores.ravel()
    activeCount = int(np.sum(flatTrans > 0))
    print(f"Selective transition candidates boosted: {activeCount:,} ({activeCount / len(flatTrans) * 100:.2f}%)")
    
    # 6. Bayesian Log-Odds Fusion (Beta = 2.5)
    baseLogits = np.log(np.clip(balancedBase, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(balancedBase, 1e-6, 1.0 - 1e-6)))
    beta = 2.5
    boostedLogits = baseLogits + beta * flatTrans
    finalProbabilities = 1.0 / (1.0 + np.exp(-boostedLogits))
    finalProbabilities = np.clip(finalProbabilities, 0.0, 1.0)
    
    print("\nFinal Balanced Super-Ensemble:")
    print(f"  Mean: {finalProbabilities.mean():.6f}")
    print(f"  Std:  {finalProbabilities.std():.6f}")
    print(f"  Min:  {finalProbabilities.min():.6f}")
    print(f"  Max:  {finalProbabilities.max():.6f}")
    print(f"  Correlation with Champion V9: {np.corrcoef(championV9, finalProbabilities)[0, 1]:.5f}")

if __name__ == "__main__":
    evaluateBalancedEnsemble()
