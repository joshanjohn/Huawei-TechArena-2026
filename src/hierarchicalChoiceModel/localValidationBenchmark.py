import time
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from commonConfig import (
    trainDict,
)

def evaluateEnsembleCombinations():
    print("=================================================================")
    print("Evaluating Multi-Base Representations & Transition Boost on OOF")
    print("=================================================================")
    
    mfDir = "../MFNonlinearHeadEnsemble_0.826145"
    
    # Load fold index mapping
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    # Load ground truth labels
    allLabels = trainDict["r_click"].reshape(-1, 10)
    allCandidates = trainDict["r_item"].reshape(-1, 10)
    orderedLabels = allLabels[allIdx].ravel()
    
    # Load out-of-fold choice heads
    h1Oof = np.load(f"{mfDir}/headoof2_w7.npz")["hp"].ravel()
    h2Oof = np.load(f"{mfDir}/headoofcos_w7.npz")["hp"].ravel()
    h3Oof = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].ravel()
    
    aucH1 = roc_auc_score(orderedLabels, h1Oof)
    aucH2 = roc_auc_score(orderedLabels, h2Oof)
    aucH3 = roc_auc_score(orderedLabels, h3Oof)
    
    print(f"Base 1 (Bin) Head OOF AUC:    {aucH1:.6f}")
    print(f"Base 2 (Cos) Head OOF AUC:    {aucH2:.6f}")
    print(f"Base 3 (Both) Head OOF AUC:   {aucH3:.6f}")
    
    # Blend of all 3 Heads
    headsBlend = (0.20 * h1Oof + 0.15 * h2Oof + 0.65 * h3Oof)
    aucHeads = roc_auc_score(orderedLabels, headsBlend)
    print(f"Tri-Base Head Blend AUC:      {aucHeads:.6f} (Delta: {aucHeads - aucH3:+.6f})")
    
    # Build Markov Transitions from user histories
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
    
    # Test Blending Multi-Base Heads with Markov Booster
    for boostWeight in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
        candidateScores = headsBlend + boostWeight * flatMarkov
        aucBoosted = roc_auc_score(orderedLabels, candidateScores)
        print(f"Tri-Base + Markov (Weight {boostWeight:.2f}) AUC: {aucBoosted:.6f} (Delta: {aucBoosted - aucHeads:+.6f})")
        
    # Test Slate-Level Softmax Normalization
    print("\nTesting Slate-Level Softmax Temperature Calibration...")
    for temp in [0.8, 0.9, 1.0, 1.1, 1.2]:
        # Logit conversion approximation: log(p / (1 - p))
        boosted = (headsBlend + 0.15 * flatMarkov).reshape(-1, 10)
        logits = np.log(np.clip(boosted, 1e-6, 1.0 - 1e-6)) / temp
        logits -= logits.max(axis=1, keepdims=True)
        softmaxProbs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        aucCalib = roc_auc_score(orderedLabels, softmaxProbs.ravel())
        print(f"  Temperature {temp:.1f} Softmax AUC: {aucCalib:.6f}")

if __name__ == "__main__":
    evaluateEnsembleCombinations()
