import time
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import defaultdict

def evaluateUltimateLift():
    print("=================================================================")
    print("Evaluating Ultimate Lift: Deep History, Full Skips, Beta Scaling")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    trainData = np.load("data/train.npz")
    
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    allLabels = trainData["r_click"].reshape(-1, 10)
    allCandidates = trainData["r_item"].reshape(-1, 10)
    orderedLabels = allLabels[allIdx].ravel()
    
    base1Preds = np.load(f"{mfDir}/headoof2_w7.npz")["hp"].ravel()
    base2Preds = np.load(f"{mfDir}/headoofcos_w7.npz")["hp"].ravel()
    base3Preds = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].ravel()
    
    blendPreds = 0.50 * base1Preds + 0.10 * base2Preds + 0.40 * base3Preds
    blendAuc = roc_auc_score(orderedLabels, blendPreds)
    print(f"Base Blend OOF AUC: {blendAuc:.6f}")
    
    historyLengths = trainData["e_hlen"]
    historyItems = trainData["e_hitem"]
    
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    trans3 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for eventIndex in range(len(historyLengths)):
        length = historyLengths[eventIndex]
        if length >= 2:
            seq = historyItems[eventIndex, :length]
            for itemA, itemB in zip(seq[:-1], seq[1:]):
                trans1[(itemA, itemB)] += 1
                itemOutDegrees[itemA] += 1
            if length >= 3:
                for itemA, itemC in zip(seq[:-2], seq[2:]):
                    trans2[(itemA, itemC)] += 1
            if length >= 4:
                for itemA, itemD in zip(seq[:-3], seq[3:]):
                    trans3[(itemA, itemD)] += 1
                    
    numEvents = len(allIdx)
    alpha = 5.0
    maxLookback = 20
    decayGamma = 0.90
    
    transScores = np.zeros((numEvents, 10), dtype=np.float32)
    
    for k, idx in enumerate(allIdx):
        length = historyLengths[idx]
        if length > 0:
            mask = historyItems[idx] >= 0
            inHistory = np.isin(allCandidates[idx], historyItems[idx][mask])
            
            for lookback in range(min(maxLookback, length)):
                histItem = historyItems[idx, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                weight = decayGamma ** lookback
                
                for c in range(10):
                    if not inHistory[c]:
                        cand = allCandidates[idx, c]
                        c1 = trans1.get((histItem, cand), 0)
                        c2 = trans2.get((histItem, cand), 0)
                        c3 = trans3.get((histItem, cand), 0)
                        if c1 > 0 or c2 > 0 or c3 > 0:
                            score = (float(c1) + 0.6 * float(c2) + 0.3 * float(c3)) / denominator
                            transScores[k, c] += weight * score
                            
    flatTrans = transScores.ravel()
    baseLogits = np.log(np.clip(blendPreds, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(blendPreds, 1e-6, 1.0 - 1e-6)))
    
    print("\n--- Scaling Beta from 20 to 100 on Deep History (Lookback 20, Gamma 0.90) ---")
    for beta in [20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 100.0]:
        boostedLogits = baseLogits + beta * flatTrans
        boostedProbs = 1.0 / (1.0 + np.exp(-boostedLogits))
        auc = roc_auc_score(orderedLabels, boostedProbs)
        print(f"  Beta {beta:5.1f} -> AUC: {auc:.6f} (Delta: {auc - blendAuc:+.6f})")

if __name__ == "__main__":
    evaluateUltimateLift()
