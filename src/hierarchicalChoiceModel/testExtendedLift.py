import time
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import defaultdict

def evaluateExtendedLift():
    print("=================================================================")
    print("Evaluating Extended Lift: Beta Scaling, Recency, Frequency")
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
                    
    numEvents = len(allIdx)
    alpha = 5.0
    maxLookback = 12
    decayGamma = 0.85
    
    transScores = np.zeros((numEvents, 10), dtype=np.float32)
    recencyScores = np.zeros((numEvents, 10), dtype=np.float32)
    freqScores = np.zeros((numEvents, 10), dtype=np.float32)
    
    for k, idx in enumerate(allIdx):
        length = historyLengths[idx]
        if length > 0:
            hist = historyItems[idx, :length]
            candRow = allCandidates[idx]
            
            # Recency and frequency features
            for c in range(10):
                cand = candRow[c]
                positions = np.where(hist == cand)[0]
                if len(positions) > 0:
                    lastPos = positions[-1]
                    dist = length - 1 - lastPos
                    recencyScores[k, c] = 1.0 / (dist + 1.0)
                    freqScores[k, c] = float(len(positions)) / float(length)
                else:
                    # Non-repeat item transition
                    for lookback in range(min(maxLookback, length)):
                        histItem = historyItems[idx, length - 1 - lookback]
                        outDegree = itemOutDegrees[histItem]
                        denominator = float(outDegree) + alpha
                        weight = decayGamma ** lookback
                        c1 = trans1.get((histItem, cand), 0)
                        c2 = trans2.get((histItem, cand), 0)
                        if c1 > 0 or c2 > 0:
                            transScores[k, c] += weight * ((float(c1) + 0.6 * float(c2)) / denominator)
                            
    flatTrans = transScores.ravel()
    flatRec = recencyScores.ravel()
    flatFreq = freqScores.ravel()
    baseLogits = np.log(np.clip(blendPreds, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(blendPreds, 1e-6, 1.0 - 1e-6)))
    
    print("\n--- Testing Higher Betas on Depth 12 ---")
    for beta in [8.0, 10.0, 12.0, 15.0, 18.0, 20.0]:
        boostedLogits = baseLogits + beta * flatTrans
        boostedProbs = 1.0 / (1.0 + np.exp(-boostedLogits))
        auc = roc_auc_score(orderedLabels, boostedProbs)
        print(f"  Trans Beta {beta:.1f} -> AUC: {auc:.6f} (Delta: {auc - blendAuc:+.6f})")
        
    print("\n--- Joint Optimization of Trans + Recency + Frequency ---")
    for betaTrans in [10.0, 12.0, 15.0]:
        for betaRec in [0.0, 0.5, 1.0, 1.5]:
            for betaFreq in [0.0, 0.5, 1.0]:
                boostedLogits = baseLogits + betaTrans * flatTrans + betaRec * flatRec + betaFreq * flatFreq
                boostedProbs = 1.0 / (1.0 + np.exp(-boostedLogits))
                auc = roc_auc_score(orderedLabels, boostedProbs)
                print(f"  Trans {betaTrans:.1f}, Rec {betaRec:.1f}, Freq {betaFreq:.1f} -> AUC: {auc:.6f}")

if __name__ == "__main__":
    evaluateExtendedLift()
