import time
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from commonConfig import (
    trainDict,
)

def evaluateUnifiedHurdleAndMarkov():
    print("=================================================================")
    print("Testing Unified Two-Stage Hurdle + Markov Transition Engine")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "../MFNonlinearHeadEnsemble_0.826145"
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    allLabels = trainDict["r_click"].reshape(-1, 10)[allIdx]
    hBoth = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].reshape(-1, 10)
    basePreds = hBoth.ravel()
    baseGlobalAuc = roc_auc_score(allLabels.ravel(), basePreds)
    print(f"Base Head OOF Global AUC: {baseGlobalAuc:.6f}")
    
    # 1. Event Level Target and Features
    eventHasClick = (allLabels.sum(axis=1) > 0).astype(int)
    users = trainDict["e_user"][allIdx]
    historyLengths = trainDict["e_hlen"][allIdx].astype(float)
    timestamps = trainDict["e_ts"][allIdx]
    historyTimestamps = trainDict["e_hts"][allIdx]
    
    allCandidates = trainDict["r_item"].reshape(-1, 10)[allIdx]
    itemPopularity = np.bincount(trainDict["r_item"], minlength=50000)
    
    slatePopularityMax = np.log1p(itemPopularity[allCandidates].max(axis=1))
    slatePopularityMean = np.log1p(itemPopularity[allCandidates].mean(axis=1))
    slateChoiceMax = hBoth.max(axis=1)
    slateChoiceSum = hBoth.sum(axis=1)
    
    numUsers = 54457
    userTotalEvents = np.bincount(users, minlength=numUsers)
    userTotalClicks = np.bincount(users, weights=eventHasClick, minlength=numUsers)
    userSmoothedRate = (userTotalClicks[users] + 5.0 * 0.636) / (userTotalEvents[users] + 5.0)
    userLogEvents = np.log1p(userTotalEvents[users])
    
    lastClickTs = np.where(historyLengths > 0, historyTimestamps[np.arange(len(allIdx)), np.maximum(historyLengths.astype(int) - 1, 0)], 0)
    gapMinutes = np.log1p(np.maximum(timestamps - lastClickTs, 0) / 60.0)
    
    featureMatrix = np.column_stack([
        slateChoiceSum,
        slateChoiceMax,
        userSmoothedRate,
        userLogEvents,
        historyLengths,
        gapMinutes,
        slatePopularityMax,
        slatePopularityMean,
    ]).astype(np.float32)
    
    # 5-fold CV to evaluate event classifier
    foldSize = len(allIdx) // 5
    oofEventProbs = np.zeros(len(allIdx), dtype=np.float32)
    
    lgbParams = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "verbose": -1,
        "n_jobs": 4,
        "random_state": 42,
    }
    
    for fold in range(5):
        valSlice = slice(fold * foldSize, (fold + 1) * foldSize)
        trainMask = np.ones(len(allIdx), dtype=bool)
        trainMask[valSlice] = False
        
        trainDs = lgb.Dataset(featureMatrix[trainMask], eventHasClick[trainMask])
        valDs = lgb.Dataset(featureMatrix[valSlice], eventHasClick[valSlice], reference=trainDs)
        
        booster = lgb.train(lgbParams, trainDs, num_boost_round=150, valid_sets=[valDs])
        oofEventProbs[valSlice] = booster.predict(featureMatrix[valSlice])
        
    eventAuc = roc_auc_score(eventHasClick, oofEventProbs)
    print(f"Stage 1 Event Click Detection AUC: {eventAuc:.6f}")
    
    # 2. Extract Deep Markov Transitions
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    rawHistoryLengths = trainDict["e_hlen"]
    rawHistoryItems = trainDict["e_hitem"]
    
    for e in range(len(rawHistoryLengths)):
        length = rawHistoryLengths[e]
        if length >= 2:
            seq = rawHistoryItems[e, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                trans1[(a, b)] += 1
                itemOutDegrees[a] += 1
            if length >= 3:
                for a, c in zip(seq[:-2], seq[2:]):
                    trans2[(a, c)] += 1
                    
    numEvents = len(allIdx)
    transScores = np.zeros((numEvents, 10), dtype=np.float32)
    alpha = 5.0
    decayGamma = 0.75
    maxLookback = 7
    
    for k, idx in enumerate(allIdx):
        length = rawHistoryLengths[idx]
        if length > 0:
            m = rawHistoryItems[idx] >= 0
            inh = np.isin(allCandidates[idx], rawHistoryItems[idx][m])
            
            for lookback in range(min(maxLookback, length)):
                histItem = rawHistoryItems[idx, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                rw = decayGamma ** lookback
                
                for c in range(10):
                    if not inh[c]:
                        cand = allCandidates[idx, c]
                        c1 = trans1.get((histItem, cand), 0)
                        c2 = trans2.get((histItem, cand), 0)
                        if c1 > 0 or c2 > 0:
                            transScores[k, c] += rw * ((float(c1) + 0.6 * float(c2)) / denominator)
                            
    # 3. Combine: Conditional Choice Probabilities + Markov Boost * Event Propensity
    conditionalChoice = hBoth / np.maximum(slateChoiceSum[:, None], 1e-6)
    
    # Convert conditional choice to log-odds and apply Markov boost
    choiceLogits = np.log(np.clip(conditionalChoice, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(conditionalChoice, 1e-6, 1.0 - 1e-6)))
    boostedChoiceLogits = choiceLogits + 3.5 * transScores
    boostedChoiceProbs = 1.0 / (1.0 + np.exp(-boostedChoiceLogits))
    # Re-normalize within slate
    boostedChoiceProbs = boostedChoiceProbs / np.maximum(boostedChoiceProbs.sum(axis=1, keepdims=True), 1e-6)
    
    # Modulate by Stage 1 Event Propensity
    for eventWeight in [0.5, 0.7, 0.85, 1.0]:
        modulatedEventRate = (slateChoiceSum ** (1.0 - eventWeight)) * (oofEventProbs ** eventWeight)
        finalUnifiedPreds = (modulatedEventRate[:, None] * boostedChoiceProbs).ravel()
        finalAuc = roc_auc_score(allLabels.ravel(), finalUnifiedPreds)
        diff = finalAuc - baseGlobalAuc
        print(f"Unified Hurdle-Markov (Weight {eventWeight:.2f}) -> AUC: {finalAuc:.6f} (Delta: {diff:+.6f})")

if __name__ == "__main__":
    evaluateUnifiedHurdleAndMarkov()
