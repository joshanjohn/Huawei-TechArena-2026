import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score as rocAucScore
from collections import defaultdict
from scipy.optimize import minimize

def runHyperparameterTuning():
    print("=================================================================")
    print("Systematic Hyperparameter Tuning & Optimal Parameter Search")
    print("Evaluating on Official Protocol: First Event Per User After Cutoff (tf)")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    trainData = np.load("data/train.npz")
    
    # 1. Prepare Cutoff Benchmark Split
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (trainData["e_ts"] - baseTimestamp) // secondsInDay
    cutoffDay = 5
    fitIndices = np.flatnonzero(days < cutoffDay)
    testIndices = np.flatnonzero(days >= cutoffDay)
    testUsers = trainData["e_user"][testIndices]
    uniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    tf = testIndices[np.sort(firstIndices)]
    
    print(f"Total training events: {len(testUsers):,}")
    print(f"Fit window (Days 0-4): {len(fitIndices):,} events")
    print(f"Validation target (tf, first event per user): {len(tf):,} events ({len(tf) * 10:,} rows)")
    
    # 2. Load Base Model for Cutoff Day 5
    modelWeights = torch.load(f"{mfDir}/mfboth_c5.pt")
    itemVectors = modelWeights["V"].numpy()
    userVectors = modelWeights["U"].numpy()
    itemBiases = modelWeights["bi"].numpy()
    userNullBiases = modelWeights["nb"].numpy()
    
    tfCandidates = trainData["r_item"].reshape(-1, 10)[tf]
    tfUsers = trainData["e_user"][tf]
    tfLabels = trainData["r_click"].reshape(-1, 10)[tf].ravel()
    
    # Base dot product choice probabilities
    scores = np.einsum("ed,ecd->ec", userVectors[tfUsers], itemVectors[tfCandidates]) + itemBiases[tfCandidates]
    nullLogits = userNullBiases[tfUsers][:, None]
    eventLogits = np.concatenate([scores, nullLogits], 1)
    eventLogits -= eventLogits.max(1, keepdims=True)
    baseProbabilities = (np.exp(eventLogits) / np.exp(eventLogits).sum(1, keepdims=True))[:, :10]
    
    flatBase = baseProbabilities.ravel()
    baselineAuc = rocAucScore(tfLabels, flatBase)
    print(f"\n[Baseline] Raw Matrix Factorization Cutoff AUC: {baselineAuc:.6f}")
    
    # 3. Extract Deep History Attention Similarity Signals
    print("\n[Stage 1/4] Extracting Deep Item-to-History Attention Manifolds...")
    normalizedItemVectors = itemVectors / (np.linalg.norm(itemVectors, axis=1, keepdims=True) + 1e-9)
    historyItems = trainData["e_hitem"][tf]
    historyMask = historyItems >= 0
    numTf = len(tf)
    
    maxSim = np.zeros((numTf, 10), dtype=np.float32)
    top3Sim = np.zeros((numTf, 10), dtype=np.float32)
    recSim = np.zeros((numTf, 10), dtype=np.float32)
    meanSim = np.zeros((numTf, 10), dtype=np.float32)
    
    for i in range(numTf):
        if historyMask[i].any():
            hVecs = normalizedItemVectors[historyItems[i, historyMask[i]]]
            cVecs = normalizedItemVectors[tfCandidates[i]]
            sims = cVecs @ hVecs.T
            maxSim[i] = sims.max(axis=1)
            meanSim[i] = sims.mean(axis=1)
            recSim[i] = sims[:, -1]
            if sims.shape[1] >= 3:
                top3Sim[i] = np.partition(sims, -3, axis=1)[:, -3:].mean(axis=1)
            else:
                top3Sim[i] = sims.mean(axis=1)
                
    flatMax = maxSim.ravel()
    flatTop3 = top3Sim.ravel()
    flatRec = recSim.ravel()
    flatMean = meanSim.ravel()
    
    print(f"  -> Extracted maxSim, top3Sim, recSim, meanSim in {time.time() - startTime:.2f}s")
    
    # 4. Extract Multi-Hop Sequential Transitions Strictly from Fit Window
    print("\n[Stage 2/4] Extracting Multi-Hop Sequential Graph Transitions...")
    historyLengths = trainData["e_hlen"]
    fullHistoryItems = trainData["e_hitem"]
    
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for eventIndex in fitIndices:
        length = historyLengths[eventIndex]
        if length >= 2:
            seq = fullHistoryItems[eventIndex, :length]
            for itemA, itemB in zip(seq[:-1], seq[1:]):
                trans1[(itemA, itemB)] += 1
                itemOutDegrees[itemA] += 1
            if length >= 3:
                for itemA, itemC in zip(seq[:-2], seq[2:]):
                    trans2[(itemA, itemC)] += 1
                    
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
    print(f"  -> Extracted transition graph scores in {time.time() - startTime:.2f}s")
    
    # 5. Grid Search over Attention Weights
    print("\n[Stage 3/4] Tuning Attention Weights & Temperature Calibration...")
    bestAttentionScore = baselineAuc
    bestWeights = (0.0, 0.0, 0.0, 0.0)
    
    wMaxList = [0.010, 0.015, 0.020, 0.025]
    wTop3List = [0.010, 0.015, 0.020, 0.025]
    wRecList = [0.005, 0.010, 0.015]
    wMeanList = [0.0, 0.005, 0.010]
    
    # Subsample 15,000 events for ultra-fast coarse grid search
    subIndices = np.random.RandomState(42).choice(numTf, 15000, replace=False)
    subRowIndices = np.concatenate([np.arange(idx * 10, idx * 10 + 10) for idx in subIndices])
    
    subLabels = tfLabels[subRowIndices]
    subBase = flatBase[subRowIndices]
    subMax = flatMax[subRowIndices]
    subTop3 = flatTop3[subRowIndices]
    subRec = flatRec[subRowIndices]
    subMean = flatMean[subRowIndices]
    subTrans = flatTrans[subRowIndices]
    
    for wMax in wMaxList:
        for wTop3 in wTop3List:
            for wRec in wRecList:
                for wMean in wMeanList:
                    combinedSignal = subBase + wMax * subMax + wTop3 * subTop3 + wRec * subRec + wMean * subMean
                    auc = rocAucScore(subLabels, combinedSignal)
                    if auc > bestAttentionScore:
                        bestAttentionScore = auc
                        bestWeights = (wMax, wTop3, wRec, wMean)
                        
    wMaxOpt, wTop3Opt, wRecOpt, wMeanOpt = bestWeights
    print(f"  -> Best Attention Weights: wMax={wMaxOpt:.3f}, wTop3={wTop3Opt:.3f}, wRec={wRecOpt:.3f}, wMean={wMeanOpt:.3f}")
    
    # Validate best weights on full tf dataset
    fullAttentionSignal = flatBase + wMaxOpt * flatMax + wTop3Opt * flatTop3 + wRecOpt * flatRec + wMeanOpt * flatMean
    fullAttentionAuc = rocAucScore(tfLabels, fullAttentionSignal)
    print(f"  -> Full Cutoff tf AUC with Optimal Attention: {fullAttentionAuc:.6f} (Delta: {fullAttentionAuc - baselineAuc:+.6f})")
    
    # 6. Fine-Tuning Bayesian Log-Odds Beta & Softmax Temperature Calibration
    print("\n[Stage 4/4] Fine-Tuning Sequence Boost Beta & Temperature Calibration...")
    bestFinalAuc = fullAttentionAuc
    bestBeta = 0.0
    bestTemp = 1.0
    
    for betaVal in [0.0, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]:
        clippedBase = np.clip(fullAttentionSignal, 1e-6, 1.0 - 1e-6)
        baseLogits = np.log(clippedBase / (1.0 - clippedBase))
        boostedLogits = baseLogits + betaVal * flatTrans
        
        # Test temperature scaling
        for tempVal in [0.90, 0.95, 1.00, 1.05, 1.10]:
            scaledLogits = boostedLogits / tempVal
            probs = 1.0 / (1.0 + np.exp(-scaledLogits))
            auc = rocAucScore(tfLabels, probs)
            if auc > bestFinalAuc:
                bestFinalAuc = auc
                bestBeta = betaVal
                bestTemp = tempVal
                print(f"  [New Best] Beta={betaVal:.2f}, Temp={tempVal:.2f} -> AUC: {auc:.6f} (Gain: {auc - baselineAuc:+.6f})")
                
    print(f"\n=================================================================")
    print("TUNING COMPLETE — FINAL OPTIMAL PARAMETERS:")
    print(f"  Optimal wMax:        {wMaxOpt:.4f}")
    print(f"  Optimal wTop3:       {wTop3Opt:.4f}")
    print(f"  Optimal wRec:        {wRecOpt:.4f}")
    print(f"  Optimal wMean:       {wMeanOpt:.4f}")
    print(f"  Optimal Beta:        {bestBeta:.2f}")
    print(f"  Optimal Temperature: {bestTemp:.2f}")
    print(f"  Peak Cutoff AUC:     {bestFinalAuc:.6f} (+{bestFinalAuc - baselineAuc:.6f} lift over baseline)")
    print(f"  Total elapsed time:  {time.time() - startTime:.2f} seconds")
    print("=================================================================")

if __name__ == "__main__":
    runHyperparameterTuning()
