import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score as rocAucScore
from collections import defaultdict

def evaluateRefinedPipeline():
    print("=================================================================")
    print("Evaluating Refined Deep Attention + Calibrated Foundation")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    trainData = np.load("data/train.npz")
    
    # 1. Evaluate on Day 5 Cutoff tf Benchmark (First event per user after cutoff)
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (trainData["e_ts"] - baseTimestamp) // secondsInDay
    cutoffDay = 5
    fitIndices = np.flatnonzero(days < cutoffDay)
    testIndices = np.flatnonzero(days >= cutoffDay)
    testUsers = trainData["e_user"][testIndices]
    uniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    tf = testIndices[np.sort(firstIndices)]
    
    # Load base model for cutoff
    modelWeights = torch.load(f"{mfDir}/mfboth_c5.pt")
    itemVectors = modelWeights["V"].numpy()
    userVectors = modelWeights["U"].numpy()
    itemBiases = modelWeights["bi"].numpy()
    userNullBiases = modelWeights["nb"].numpy()
    
    tfCandidates = trainData["r_item"].reshape(-1, 10)[tf]
    tfUsers = trainData["e_user"][tf]
    tfLabels = trainData["r_click"].reshape(-1, 10)[tf].ravel()
    
    # Compute base choice probabilities
    scores = np.einsum("ed,ecd->ec", userVectors[tfUsers], itemVectors[tfCandidates]) + itemBiases[tfCandidates]
    nullLogits = userNullBiases[tfUsers][:, None]
    eventLogits = np.concatenate([scores, nullLogits], 1)
    eventLogits -= eventLogits.max(1, keepdims=True)
    baseProbabilities = (np.exp(eventLogits) / np.exp(eventLogits).sum(1, keepdims=True))[:, :10]
    
    flatBase = baseProbabilities.ravel()
    baseAuc = rocAucScore(tfLabels, flatBase)
    print(f"Base MF Cutoff Benchmark AUC: {baseAuc:.6f}")
    
    # Compute normalized item vectors for deep attention similarity
    normalizedItemVectors = itemVectors / (np.linalg.norm(itemVectors, axis=1, keepdims=True) + 1e-9)
    historyItems = trainData["e_hitem"][tf]
    historyMask = historyItems >= 0
    numTf = len(tf)
    
    maxSim = np.zeros((numTf, 10), dtype=np.float32)
    top3Sim = np.zeros((numTf, 10), dtype=np.float32)
    recSim = np.zeros((numTf, 10), dtype=np.float32)
    
    for i in range(numTf):
        if historyMask[i].any():
            hVecs = normalizedItemVectors[historyItems[i, historyMask[i]]]
            cVecs = normalizedItemVectors[tfCandidates[i]]
            sims = cVecs @ hVecs.T
            maxSim[i] = sims.max(axis=1)
            recSim[i] = sims[:, -1]
            if sims.shape[1] >= 3:
                top3Sim[i] = np.partition(sims, -3, axis=1)[:, -3:].mean(axis=1)
            else:
                top3Sim[i] = sims.mean(axis=1)
                
    flatMax = maxSim.ravel()
    flatTop3 = top3Sim.ravel()
    flatRec = recSim.ravel()
    
    # Sequential transition from fit window
    historyLengths = trainData["e_hlen"]
    fullHistoryItems = trainData["e_hitem"]
    
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for eventIndex in fitIndices:
        length = historyLengths[eventIndex]
        if length >= 2:
            seq = fullHistoryItems[eventIndex, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                trans1[(a, b)] += 1
                itemOutDegrees[a] += 1
            if length >= 3:
                for a, c in zip(seq[:-2], seq[2:]):
                    trans2[(a, c)] += 1
                    
    alpha = 5.0
    decayGamma = 0.70
    maxLookback = 5
    transScores = np.zeros((numTf, 10), dtype=np.float32)
    
    for k, idx in enumerate(tf):
        length = historyLengths[idx]
        if length > 0:
            mask = fullHistoryItems[idx] >= 0
            inHistory = np.isin(tfCandidates[k], fullHistoryItems[idx][mask])
            for lookback in range(min(maxLookback, length)):
                histItem = fullHistoryItems[idx, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                weight = decayGamma ** lookback
                for c in range(10):
                    if not inHistory[c]:
                        candItem = tfCandidates[k, c]
                        c1 = trans1.get((histItem, candItem), 0)
                        c2 = trans2.get((histItem, candItem), 0)
                        if c1 > 0 or c2 > 0:
                            transScores[k, c] += weight * ((float(c1) + 0.6 * float(c2)) / denominator)
                            
    flatTrans = transScores.ravel()
    
    # Combined attention and calibrated sequence boost
    print("\n--- Evaluating Joint Attention + Transition Lift on Cutoff Benchmark ---")
    for beta in [0.0, 1.0, 1.5, 2.0]:
        attentionScore = 0.015 * flatMax + 0.020 * flatTop3 + 0.010 * flatRec
        baseLogits = np.log(np.clip(flatBase + attentionScore, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(flatBase + attentionScore, 1e-6, 1.0 - 1e-6)))
        boostedLogits = baseLogits + beta * flatTrans
        finalProbs = 1.0 / (1.0 + np.exp(-boostedLogits))
        auc = rocAucScore(tfLabels, finalProbs)
        print(f"  Beta: {beta:.1f} -> Cutoff AUC: {auc:.6f} (Total Delta: {auc - baseAuc:+.6f})")

if __name__ == "__main__":
    evaluateRefinedPipeline()
