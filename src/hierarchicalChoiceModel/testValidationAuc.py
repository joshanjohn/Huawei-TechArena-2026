import time
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from commonConfig import (
    trainDict,
)

def evaluateValidationAucLift():
    print("Evaluating AUC lift on correctly aligned Out-Of-Fold predictions...")
    
    oofData = np.load("../MFNonlinearHeadEnsemble_0.826145/headoofboth_w7.npz")
    rawHp = oofData["hp"] # shape (numEvents, 10)
    
    idxs = [np.load(f"../MFNonlinearHeadEnsemble_0.826145/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    historyLengths = trainDict["e_hlen"]
    historyItems = trainDict["e_hitem"]
    allLabels = trainDict["r_click"].reshape(-1, 10)
    allCandidates = trainDict["r_item"].reshape(-1, 10)
    
    orderedLabels = allLabels[allIdx].ravel()
    orderedOofPreds = rawHp.ravel()
    
    baseAuc = roc_auc_score(orderedLabels, orderedOofPreds)
    print(f"Base Head OOF AUC (Aligned): {baseAuc:.6f}")
    
    # Build Markov transitions from training histories
    transitionCounts = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for e in range(len(historyLengths)):
        length = historyLengths[e]
        if length >= 2:
            seq = historyItems[e, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                transitionCounts[(a, b)] += 1
                itemOutDegrees[a] += 1
                
    numEvents = len(rawHp)
    markovScores = np.zeros((numEvents, 10), dtype=np.float32)
    weights = [1.0, 0.6, 0.36]
    alpha = 5.0
    
    for k, idx in enumerate(allIdx):
        length = historyLengths[idx]
        if length > 0:
            for lookback in range(min(3, length)):
                histItem = historyItems[idx, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                w = weights[lookback]
                
                for c in range(10):
                    cand = allCandidates[idx, c]
                    count = transitionCounts.get((histItem, cand), 0)
                    if count > 0:
                        markovScores[k, c] += w * (float(count) / denominator)
                        
    flatMarkov = markovScores.ravel()
    
    # Evaluate lifts with varying weights
    for boostWeight in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
        blended = orderedOofPreds + boostWeight * flatMarkov
        blendedAuc = roc_auc_score(orderedLabels, blended)
        diff = blendedAuc - baseAuc
        print(f"Boost Weight {boostWeight:.3f} -> Blended AUC: {blendedAuc:.6f} (Delta: {diff:+.6f})")

if __name__ == "__main__":
    evaluateValidationAucLift()
