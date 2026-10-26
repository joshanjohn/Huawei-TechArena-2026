import time
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from commonConfig import (
    trainDict,
)

def evaluateLogitBoostLift():
    print("=================================================================")
    print("Evaluating Logit-Space Markov Transition Boost vs Linear Boost")
    print("=================================================================")
    
    mfDir = "../MFNonlinearHeadEnsemble_0.826145"
    
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    allLabels = trainDict["r_click"].reshape(-1, 10)
    allCandidates = trainDict["r_item"].reshape(-1, 10)
    orderedLabels = allLabels[allIdx].ravel()
    
    # Load base predictions (Base 3 OOF Head)
    basePreds = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].ravel()
    baseAuc = roc_auc_score(orderedLabels, basePreds)
    print(f"Base Head OOF AUC: {baseAuc:.6f}")
    
    # Build Markov Transitions
    historyLengths = trainDict["e_hlen"]
    historyItems = trainDict["e_hitem"]
    
    transitionCounts = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for e in range(len(historyLengths)):
        length = historyLengths[e]
        if length >= 2:
            seq = historyItems[e, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                transitionCounts[(a, b)] += 1
                itemOutDegrees[a] += 1
                
    numEvents = len(allIdx)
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
    
    # Linear Boost vs Logit Boost
    print("\n--- Linear Probability Boost ---")
    for weight in [0.05, 0.10, 0.15, 0.20]:
        linearPreds = np.clip(basePreds + weight * flatMarkov, 0.0, 1.0)
        linearAuc = roc_auc_score(orderedLabels, linearPreds)
        print(f"  Linear Weight {weight:.2f}: AUC = {linearAuc:.6f} (Delta: {linearAuc - baseAuc:+.6f})")
        
    print("\n--- Bayesian Logit-Odds Boost ---")
    baseLogits = np.log(np.clip(basePreds, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(basePreds, 1e-6, 1.0 - 1e-6)))
    for beta in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
        boostedLogits = baseLogits + beta * flatMarkov
        logitPreds = 1.0 / (1.0 + np.exp(-boostedLogits))
        logitAuc = roc_auc_score(orderedLabels, logitPreds)
        print(f"  Logit Beta {beta:.1f}:   AUC = {logitAuc:.6f} (Delta: {logitAuc - baseAuc:+.6f})")

if __name__ == "__main__":
    evaluateLogitBoostLift()
