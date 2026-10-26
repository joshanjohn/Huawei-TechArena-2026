import os
import numpy as np
import pandas as pd
from collections import defaultdict
from commonConfig import (
    projectRoot,
    evalDict,
    trainDict,
    evalRowIdsPath,
)

def evaluateRefinedEnsemble():
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    # 1. Load Champion V9 Components
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = np.load(os.path.join(mfDir, "headx_W7.npy")).ravel()
    e2eW7 = np.load(os.path.join(mfDir, "e2e_W7.npy")).ravel()
    
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    
    headbBothW7 = np.load(os.path.join(mfDir, "headb_both_W7.npy")).ravel()
    stackBothW7 = np.load(os.path.join(mfDir, "stackboth_W7.npy")).ravel()
    headxBothW7 = np.load(os.path.join(mfDir, "headxboth_W7.npy")).ravel()
    e2eBothW7 = np.load(os.path.join(mfDir, "e2eboth_W7.npy")).ravel()
    
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    championV9 = 0.35 * v8 + 0.65 * bothBase
    
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    
    # Base Ensemble: 90% Champion V9 + 10% Cosine Direct Head
    baseEnsemble = 0.90 * championV9 + 0.10 * h2Test
    print(f"Base Ensemble: mean={baseEnsemble.mean():.6f}, std={baseEnsemble.std():.6f}")
    
    # 2. Build 1-step and 2-step skip Markov transitions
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
                        
    # 3. Compute Selective Transition Boost on non-repeat candidates
    evalLens = evalDict["e_hlen"]
    evalItems = evalDict["e_hitem"]
    evalCands = evalDict["r_item"].reshape(-1, 10)
    
    m = evalItems >= 0
    inh = ((evalCands[:, :, None] == np.where(m, evalItems, -1)[:, None, :]).sum(2) > 0)
    
    numEvents = len(evalLens)
    transitionScores = np.zeros((numEvents, 10), dtype=np.float32)
    alpha = 5.0
    recencyWeights = [1.0, 0.6, 0.36]
    
    for e in range(numEvents):
        length = evalLens[e]
        if length > 0:
            for lookback in range(min(3, length)):
                histItem = evalItems[e, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                rw = recencyWeights[lookback]
                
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
    print(f"Active non-repeat transition candidates: {activeCount:,} ({activeCount / len(flatTrans) * 100:.2f}%)")
    print(f"Transition score range: [{flatTrans.min():.6f}, {flatTrans.max():.6f}], mean={flatTrans.mean():.6f}")
    
    # 4. Bayesian Log-Odds Fusion
    baseLogits = np.log(np.clip(baseEnsemble, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(baseEnsemble, 1e-6, 1.0 - 1e-6)))
    beta = 2.0
    boostedLogits = baseLogits + beta * flatTrans
    finalProbabilities = 1.0 / (1.0 + np.exp(-boostedLogits))
    finalProbabilities = np.clip(finalProbabilities, 0.0, 1.0)
    
    print("\nRefined Super-Ensemble:")
    print(f"  Mean: {finalProbabilities.mean():.6f}")
    print(f"  Std:  {finalProbabilities.std():.6f}")
    print(f"  Min:  {finalProbabilities.min():.6f}")
    print(f"  Max:  {finalProbabilities.max():.6f}")
    print(f"  Correlation with Champion V9: {np.corrcoef(championV9, finalProbabilities)[0, 1]:.5f}")

if __name__ == "__main__":
    evaluateRefinedEnsemble()
