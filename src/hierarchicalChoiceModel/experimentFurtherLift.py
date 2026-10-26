import time
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from commonConfig import (
    trainDict,
)

def evaluateFurtherLift():
    print("=================================================================")
    print("Evaluating Advanced Lift: Higher Beta, Deeper Lookback, Skipgram")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "../MFNonlinearHeadEnsemble_0.826145"
    
    # Load fold index mapping
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    # Load ground truth labels
    allLabels = trainDict["r_click"].reshape(-1, 10)
    allCandidates = trainDict["r_item"].reshape(-1, 10)
    orderedLabels = allLabels[allIdx].ravel()
    
    # Load base predictions (Base 3 OOF Head)
    basePreds = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].ravel()
    baseAuc = roc_auc_score(orderedLabels, basePreds)
    print(f"Base Head OOF AUC: {baseAuc:.6f}")
    
    # Extract 1-step and 2-step skip transitions
    historyLengths = trainDict["e_hlen"]
    historyItems = trainDict["e_hitem"]
    
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for e in range(len(historyLengths)):
        length = historyLengths[e]
        if length >= 2:
            seq = historyItems[e, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                trans1[(a, b)] += 1
                itemOutDegrees[a] += 1
            if length >= 3:
                for a, c in zip(seq[:-2], seq[2:]):
                    trans2[(a, c)] += 1
                    
    numEvents = len(allIdx)
    alpha = 5.0
    
    # Test lookback depths: 3 vs 5 vs 7
    for maxLookback, decayGamma in [(3, 0.6), (5, 0.7), (7, 0.75)]:
        transScores = np.zeros((numEvents, 10), dtype=np.float32)
        
        for k, idx in enumerate(allIdx):
            length = historyLengths[idx]
            if length > 0:
                m = historyItems[idx] >= 0
                inh = np.isin(allCandidates[idx], historyItems[idx][m])
                
                for lookback in range(min(maxLookback, length)):
                    histItem = historyItems[idx, length - 1 - lookback]
                    outDegree = itemOutDegrees[histItem]
                    denominator = float(outDegree) + alpha
                    weight = decayGamma ** lookback
                    
                    for c in range(10):
                        if not inh[c]:
                            cand = allCandidates[idx, c]
                            c1 = trans1.get((histItem, cand), 0)
                            c2 = trans2.get((histItem, cand), 0)
                            if c1 > 0 or c2 > 0:
                                transScores[k, c] += weight * ((float(c1) + 0.6 * float(c2)) / denominator)
                                
        flatScores = transScores.ravel()
        baseLogits = np.log(np.clip(basePreds, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(basePreds, 1e-6, 1.0 - 1e-6)))
        
        print(f"\n--- Lookback Depth {maxLookback} (Gamma {decayGamma}) ---")
        for beta in [2.0, 3.0, 3.5, 4.0, 5.0]:
            boostedLogits = baseLogits + beta * flatScores
            boostedProbs = 1.0 / (1.0 + np.exp(-boostedLogits))
            auc = roc_auc_score(orderedLabels, boostedProbs)
            print(f"  Beta {beta:.1f} -> AUC: {auc:.6f} (Delta: {auc - baseAuc:+.6f})")

if __name__ == "__main__":
    evaluateFurtherLift()
