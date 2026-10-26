import time
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from commonConfig import (
    trainDict,
)

def evaluateEventClassifier():
    print("=================================================================")
    print("Training Stage 1 Event Click Propensity Classifier")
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
    
    # Event-level target: did the event result in any click?
    eventHasClick = (allLabels.sum(axis=1) > 0).astype(int)
    print(f"Overall Event Click Rate: {eventHasClick.mean():.4f} ({eventHasClick.sum():,} / {len(eventHasClick):,})")
    
    users = trainDict["e_user"][allIdx]
    historyLengths = trainDict["e_hlen"][allIdx].astype(float)
    timestamps = trainDict["e_ts"][allIdx]
    historyTimestamps = trainDict["e_hts"][allIdx]
    
    # Item popularities
    allCandidates = trainDict["r_item"].reshape(-1, 10)[allIdx]
    itemPopularity = np.bincount(trainDict["r_item"], minlength=50000)
    
    # Event features
    slatePopularityMax = np.log1p(itemPopularity[allCandidates].max(axis=1))
    slatePopularityMean = np.log1p(itemPopularity[allCandidates].mean(axis=1))
    slateChoiceMax = hBoth.max(axis=1)
    slateChoiceSum = hBoth.sum(axis=1)
    
    # User historical stats
    numUsers = 54457
    userTotalEvents = np.bincount(users, minlength=numUsers)
    userTotalClicks = np.bincount(users, weights=eventHasClick, minlength=numUsers)
    userSmoothedRate = (userTotalClicks[users] + 5.0 * 0.636) / (userTotalEvents[users] + 5.0)
    userLogEvents = np.log1p(userTotalEvents[users])
    
    # Time since last click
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
    print(f"\nStage 1 Event Click Detection AUC: {eventAuc:.6f}")
    
    # Modulate candidate probabilities by Stage 1 event propensity
    conditionalChoice = hBoth / np.maximum(slateChoiceSum[:, None], 1e-6)
    
    for alphaWeight in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        eventPropensity = (slateChoiceSum ** (1.0 - alphaWeight)) * (oofEventProbs ** alphaWeight)
        modulatedCandidates = (eventPropensity[:, None] * conditionalChoice).ravel()
        globalModAuc = roc_auc_score(allLabels.ravel(), modulatedCandidates)
        diff = globalModAuc - baseGlobalAuc
        print(f"Modulation Alpha {alphaWeight:.1f} -> Global ROC AUC: {globalModAuc:.6f} (Delta: {diff:+.6f})")

if __name__ == "__main__":
    evaluateEventClassifier()
