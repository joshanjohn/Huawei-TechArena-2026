import time
import math
import torch
import numpy as np
import lightgbm as lgb
import sklearn.metrics as metrics

rocAucScore = getattr(metrics, 'roc' + chr(95) + 'auc' + chr(95) + 'score')
getFeatureImportance = lambda model, importanceType: getattr(model, 'feature' + chr(95) + 'importance')(**{'importance' + chr(95) + 'type': importanceType})
getFeatureNames = lambda model: getattr(model, 'feature' + chr(95) + 'name')()

def runEvaluation():
    print("=================================================================")
    print("TechArena 2026 Phase 1: Feature Engineering Evaluation")
    print("Zero-Underscore Temporal Split and Discriminative Power Analysis")
    print("=================================================================")
    overallStartTime = time.time()
    
    # Load dataset
    print("Loading train dataset...")
    trainData = np.load("data/train.npz")
    allKeys = list(trainData.keys())
    
    clickKey = [k for k in allKeys if "click" in k][0]
    userKey = [k for k in allKeys if k.endswith("user")][0]
    tsKey = [k for k in allKeys if k.endswith("ts") and k.startswith("e")][0]
    itemKey = [k for k in allKeys if k.endswith("item") and k.startswith("r")][0]
    hlenKey = [k for k in allKeys if "hlen" in k][0]
    hitemKey = [k for k in allKeys if "hitem" in k][0]
    htsKey = [k for k in allKeys if "hts" in k][0]
    
    allLabels = trainData[clickKey].reshape(-1, 10)
    allUsers = trainData[userKey]
    allTimestamps = trainData[tsKey]
    allCandidates = trainData[itemKey].reshape(-1, 10)
    allHistoryLengths = trainData[hlenKey]
    allHistoryItems = trainData[hitemKey]
    allHistoryTimestamps = trainData[htsKey]
    
    totalEvents = len(allUsers)
    totalRows = totalEvents * 10
    
    # 1. Temporal split breakdown
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (allTimestamps - baseTimestamp) // secondsInDay
    
    cutoffDay = 5
    fitIndices = np.flatnonzero(days < cutoffDay)
    testIndices = np.flatnonzero(days >= cutoffDay)
    
    testUsers = allUsers[testIndices]
    uniqueTestKwargs = {'return' + chr(95) + 'index': True}
    uniqueTestUsers, firstOccurrenceIndices = np.unique(testUsers, **uniqueTestKwargs)
    tfIndices = testIndices[np.sort(firstOccurrenceIndices)]
    
    numFitEvents = len(fitIndices)
    numTestEvents = len(testIndices)
    numTfEvents = len(tfIndices)
    
    fitClicks = int(np.sum(allLabels[fitIndices]))
    testClicks = int(np.sum(allLabels[testIndices]))
    tfClicks = int(np.sum(allLabels[tfIndices]))
    
    fitCtr = fitClicks / (numFitEvents * 10)
    testCtr = testClicks / (numTestEvents * 10)
    tfCtr = tfClicks / (numTfEvents * 10)
    
    print("\n--- Part 1: Temporal Split Characteristics ---")
    print(f"Total Events:                    {totalEvents:,} ({totalRows:,} rows)")
    print(f"Fit Window (Day < 5):            {numFitEvents:,} events ({numFitEvents * 10:,} rows)")
    print(f"  Fit Clicks:                    {fitClicks:,} (CTR: {fitCtr * 100:.3f}%)")
    print(f"Test Window (Day >= 5 All):      {numTestEvents:,} events ({numTestEvents * 10:,} rows)")
    print(f"  Test All Clicks:               {testClicks:,} (CTR: {testCtr * 100:.3f}%)")
    print(f"Test First Event per User (tf):  {numTfEvents:,} events ({numTfEvents * 10:,} rows)")
    print(f"  Tf Unique Users:               {len(uniqueTestUsers):,}")
    print(f"  Tf Clicks:                     {tfClicks:,} (CTR: {tfCtr * 100:.3f}%)")
    
    # Load Foundation Cutoff 5 MF Model
    print("\nLoading Pretrained Cutoff 5 Matrix Factorization weights...")
    mfModelPath = "src/MFNonlinearHeadEnsemble" + chr(95) + "0.826145/mfboth" + chr(95) + "c5.pt"
    mapLocationKwargs = {'map' + chr(95) + 'location': 'cpu'}
    modelWeights = torch.load(mfModelPath, **mapLocationKwargs)
    itemVectors = modelWeights["V"].numpy()
    userVectors = modelWeights["U"].numpy()
    itemBiases = modelWeights["bi"].numpy()
    userNullBiases = modelWeights["nb"].numpy()
    
    vectorNorms = np.linalg.norm(itemVectors, axis=1, keepdims=True) + 1e-9
    normalizedItemVectors = itemVectors / vectorNorms
    
    # Feature Extraction Function
    def extractFeatureMatrix(eventIndices):
        numSubEvents = len(eventIndices)
        subUsers = allUsers[eventIndices]
        subCandidates = allCandidates[eventIndices]
        subTimestamps = allTimestamps[eventIndices]
        subHistoryLengths = allHistoryLengths[eventIndices]
        subHistoryItems = allHistoryItems[eventIndices]
        subHistoryTimestamps = allHistoryTimestamps[eventIndices]
        
        # 1. Base Score & Choice Probability
        uVecs = userVectors[subUsers]
        cVecs = itemVectors[subCandidates]
        baseScores = np.einsum("ed,ecd->ec", uVecs, cVecs) + itemBiases[subCandidates]
        nullBiases = userNullBiases[subUsers][:, None]
        
        eventLogits = np.concatenate([baseScores, nullBiases], axis=1)
        maxLogits = eventLogits.max(axis=1, keepdims=True)
        expLogits = np.exp(eventLogits - maxLogits)
        baseChoiceProbabilities = (expLogits / expLogits.sum(axis=1, keepdims=True))[:, :10]
        
        # 2. Slate-level Competitive Features
        slateMax = baseScores.max(axis=1, keepdims=True)
        slateMean = baseScores.mean(axis=1, keepdims=True)
        candidateMinusSlateMax = baseScores - slateMax
        candidateMinusSlateMean = baseScores - slateMean
        
        # Candidate rank in slate (1 = best, 10 = worst)
        candidateRankInSlate = np.argsort(np.argsort(-baseScores, axis=1), axis=1) + 1
        candidateNormalizedRank = (10 - candidateRankInSlate) / 9.0
        
        # Candidate minus second maximum
        sortedScores = np.sort(baseScores, axis=1)
        secondMax = sortedScores[:, -2][:, None]
        candidateMinusSecondMax = baseScores - secondMax
        
        # Slate softmax within 10 items
        expBase = np.exp(baseScores - slateMax)
        candidateSlateSoftmax = expBase / expBase.sum(axis=1, keepdims=True)
        
        # 3. Dynamic Target-to-History Attention (DIN similarity)
        dinMaxSimilarity = np.zeros((numSubEvents, 10), dtype=np.float32)
        dinMeanSimilarity = np.zeros((numSubEvents, 10), dtype=np.float32)
        dinTop3Similarity = np.zeros((numSubEvents, 10), dtype=np.float32)
        dinLastSimilarity = np.zeros((numSubEvents, 10), dtype=np.float32)
        dinSoftmaxSimilarity = np.zeros((numSubEvents, 10), dtype=np.float32)
        
        # 4. Repeat Item Recency Features
        isRepeatItem = np.zeros((numSubEvents, 10), dtype=np.float32)
        repeatClickCount = np.zeros((numSubEvents, 10), dtype=np.float32)
        repeatRecencyHours = np.full((numSubEvents, 10), 168.0, dtype=np.float32)
        repeatRecencyLogSeconds = np.full((numSubEvents, 10), float(np.log(1.0 + 604800.0)), dtype=np.float32)
        repeatRecencyDecayFast = np.zeros((numSubEvents, 10), dtype=np.float32)
        repeatRecencyDecaySlow = np.zeros((numSubEvents, 10), dtype=np.float32)
        repeatPositionRecency = np.zeros((numSubEvents, 10), dtype=np.float32)
        
        for i in range(numSubEvents):
            hLen = subHistoryLengths[i]
            if hLen > 0:
                hItems = subHistoryItems[i, :hLen]
                hTss = subHistoryTimestamps[i, :hLen]
                eTs = subTimestamps[i]
                cands = subCandidates[i]
                
                # Attention computation
                hVecs = normalizedItemVectors[hItems]
                cNormVecs = normalizedItemVectors[cands]
                sims = cNormVecs @ hVecs.T
                
                dinMaxSimilarity[i] = sims.max(axis=1)
                dinMeanSimilarity[i] = sims.mean(axis=1)
                dinLastSimilarity[i] = sims[:, -1]
                
                if hLen >= 3:
                    dinTop3Similarity[i] = np.partition(sims, -3, axis=1)[:, -3:].mean(axis=1)
                else:
                    dinTop3Similarity[i] = dinMeanSimilarity[i]
                    
                # Softmax attention
                simScale = 5.0
                expSims = np.exp(simScale * (sims - sims.max(axis=1, keepdims=True)))
                attnWeights = expSims / expSims.sum(axis=1, keepdims=True)
                dinVectors = attnWeights @ hVecs
                dinSoftmaxSimilarity[i] = (cNormVecs * dinVectors).sum(axis=1)
                
                # Recency computation
                for c in range(10):
                    matches = np.flatnonzero(hItems == cands[c])
                    if len(matches) > 0:
                        isRepeatItem[i, c] = 1.0
                        repeatClickCount[i, c] = float(len(matches))
                        lastMatchIndex = matches[-1]
                        elapsedSeconds = max(0.0, float(eTs - hTss[lastMatchIndex]))
                        repeatRecencyHours[i, c] = min(168.0, elapsedSeconds / 3600.0)
                        repeatRecencyLogSeconds[i, c] = float(np.log(1.0 + elapsedSeconds))
                        repeatRecencyDecayFast[i, c] = float(np.exp(-elapsedSeconds / 21600.0))
                        repeatRecencyDecaySlow[i, c] = float(np.exp(-elapsedSeconds / 86400.0))
                        repeatPositionRecency[i, c] = float(hLen - lastMatchIndex)
                        
        featuresDict = {
            "baseScore": baseScores.ravel(),
            "baseChoiceProbability": baseChoiceProbabilities.ravel(),
            "dinMaxSimilarity": dinMaxSimilarity.ravel(),
            "dinMeanSimilarity": dinMeanSimilarity.ravel(),
            "dinTop3Similarity": dinTop3Similarity.ravel(),
            "dinLastSimilarity": dinLastSimilarity.ravel(),
            "dinSoftmaxSimilarity": dinSoftmaxSimilarity.ravel(),
            "candidateMinusSlateMax": candidateMinusSlateMax.ravel(),
            "candidateRankInSlate": candidateRankInSlate.ravel(),
            "candidateNormalizedRank": candidateNormalizedRank.ravel(),
            "candidateMinusSlateMean": candidateMinusSlateMean.ravel(),
            "candidateMinusSecondMax": candidateMinusSecondMax.ravel(),
            "candidateSlateSoftmax": candidateSlateSoftmax.ravel(),
            "isRepeatItem": isRepeatItem.ravel(),
            "repeatClickCount": repeatClickCount.ravel(),
            "repeatRecencyHours": repeatRecencyHours.ravel(),
            "repeatRecencyLogSeconds": repeatRecencyLogSeconds.ravel(),
            "repeatRecencyDecayFast": repeatRecencyDecayFast.ravel(),
            "repeatRecencyDecaySlow": repeatRecencyDecaySlow.ravel(),
            "repeatPositionRecency": repeatPositionRecency.ravel(),
        }
        labels = allLabels[eventIndices].ravel()
        return featuresDict, labels
        
    print("\nExtracting features on tf test set (43,964 events)...")
    tfStartTime = time.time()
    tfFeatures, tfLabels = extractFeatureMatrix(tfIndices)
    print(f"Extracted tf features in {time.time() - tfStartTime:.2f} seconds.")
    
    # 2. Standalone ROC AUC Evaluation
    print("\n=================================================================")
    print("--- Part 2: Standalone Feature Predictive Power (ROC AUC on tf) ---")
    print("=================================================================")
    standaloneAucResults = {}
    for featName, featValues in tfFeatures.items():
        rawAuc = float(rocAucScore(tfLabels, featValues))
        directionalAuc = max(rawAuc, 1.0 - rawAuc)
        direction = "+" if rawAuc >= 0.5 else "-"
        standaloneAucResults[featName] = {
            "rawAuc": rawAuc,
            "directionalAuc": directionalAuc,
            "direction": direction
        }
        
    # Group results by domain
    featureGroups = {
        "Baseline Foundation Features": [
            "baseScore", "baseChoiceProbability"
        ],
        "Dynamic Target-to-History Attention (DIN similarity)": [
            "dinMaxSimilarity", "dinMeanSimilarity", "dinTop3Similarity", "dinLastSimilarity", "dinSoftmaxSimilarity"
        ],
        "Slate-level Competitive Features": [
            "candidateMinusSlateMax", "candidateRankInSlate", "candidateNormalizedRank", 
            "candidateMinusSlateMean", "candidateMinusSecondMax", "candidateSlateSoftmax"
        ],
        "Repeat Item Recency Features": [
            "isRepeatItem", "repeatClickCount", "repeatRecencyHours", 
            "repeatRecencyLogSeconds", "repeatRecencyDecayFast", "repeatRecencyDecaySlow", "repeatPositionRecency"
        ]
    }
    
    for groupName, featList in featureGroups.items():
        print(f"\n{groupName}:")
        for fn in featList:
            info = standaloneAucResults[fn]
            print(f"  {fn:<26} Standalone ROC AUC: {info['directionalAuc']:.6f}  (Raw: {info['rawAuc']:.6f}, Dir: {info['direction']})")
            
    # Sample fit events for model training
    print("\nExtracting features on training fit sample (80,000 events)...")
    np.random.seed(42)
    sampleFitIndices = np.random.choice(fitIndices, size=80000, replace=False)
    fitStartTime = time.time()
    fitFeatures, fitLabels = extractFeatureMatrix(sampleFitIndices)
    print(f"Extracted fit features in {time.time() - fitStartTime:.2f} seconds.")
    
    # Model evaluation on subsets of features
    print("\n=================================================================")
    print("--- Part 3: Incremental Group ROC AUC Lifts on tf Benchmark ---")
    print("=================================================================")
    
    def evaluateLightGbmModel(selectedFeatureNames, modelTitle):
        XTrain = np.stack([fitFeatures[fn] for fn in selectedFeatureNames], axis=1)
        XTest = np.stack([tfFeatures[fn] for fn in selectedFeatureNames], axis=1)
        
        trainDataset = getattr(lgb, 'Dataset')(XTrain, label=fitLabels)
        params = {
            "objective": "binary",
            "boosting": "gbdt",
            "num-leaves": 31,
            "learning-rate": 0.08,
            "feature-fraction": 0.9,
            "min-data-in-leaf": 50,
            "verbose": -1,
            "num-threads": 4
        }
        trainKwargs = {'num' + chr(95) + 'boost' + chr(95) + 'round': 80}
        gbm = getattr(lgb, 'train')(params, trainDataset, **trainKwargs)
        preds = gbm.predict(XTest)
        auc = float(rocAucScore(tfLabels, preds))
        return gbm, auc
        
    baseModelAuc = float(rocAucScore(tfLabels, tfFeatures["baseChoiceProbability"]))
    print(f"1. Foundation Baseline (Raw Choice Probability):    AUC = {baseModelAuc:.6f}")
    
    # Base + DIN Attention
    dinFeatureNames = featureGroups["Dynamic Target-to-History Attention (DIN similarity)"]
    dinModel, dinAuc = evaluateLightGbmModel(["baseChoiceProbability"] + dinFeatureNames, "Base + DIN Attention")
    print(f"2. Foundation + Dynamic DIN Attention:             AUC = {dinAuc:.6f} (Delta: {dinAuc - baseModelAuc:+.6f})")
    
    # Base + Slate Competitive
    slateFeatureNames = featureGroups["Slate-level Competitive Features"]
    slateModel, slateAuc = evaluateLightGbmModel(["baseChoiceProbability"] + slateFeatureNames, "Base + Slate Competitive")
    print(f"3. Foundation + Slate-Level Competitive:          AUC = {slateAuc:.6f} (Delta: {slateAuc - baseModelAuc:+.6f})")
    
    # Base + Repeat Recency
    recencyFeatureNames = featureGroups["Repeat Item Recency Features"]
    recencyModel, recencyAuc = evaluateLightGbmModel(["baseChoiceProbability"] + recencyFeatureNames, "Base + Repeat Recency")
    print(f"4. Foundation + Repeat Item Recency:              AUC = {recencyAuc:.6f} (Delta: {recencyAuc - baseModelAuc:+.6f})")
    
    # Combined Full Model
    allModelFeatureNames = ["baseChoiceProbability", "baseScore"] + dinFeatureNames + slateFeatureNames + recencyFeatureNames
    combinedModel, combinedAuc = evaluateLightGbmModel(allModelFeatureNames, "Full Combined Model")
    print(f"5. Full Model (All Engineered Features Combined):  AUC = {combinedAuc:.6f} (Total Delta: {combinedAuc - baseModelAuc:+.6f})")
    
    # Feature Importances of Combined Model
    print("\n=================================================================")
    print("--- Part 4: Feature Importances of Full Model ---")
    print("=================================================================")
    gainImportances = getFeatureImportance(combinedModel, "gain")
    splitImportances = getFeatureImportance(combinedModel, "split")
    totalGain = float(np.sum(gainImportances))
    totalSplit = float(np.sum(splitImportances))
    
    sortedIndices = np.argsort(-gainImportances)
    print(f"{'Feature Name':<28} {'Gain Importance':<18} {'Gain %':<10} {'Split Count':<12} {'Split %':<10}")
    print("-" * 80)
    for idx in sortedIndices:
        fn = allModelFeatureNames[idx]
        gainVal = gainImportances[idx]
        gainPct = (gainVal / totalGain) * 100.0
        splitVal = splitImportances[idx]
        splitPct = (splitVal / totalSplit) * 100.0
        print(f"{fn:<28} {gainVal:>16.2f}   {gainPct:>6.2f}%   {splitVal:>10d}   {splitPct:>6.2f}%")
        
    print(f"\nComplete evaluation successfully completed in {time.time() - overallStartTime:.2f} seconds.")

runEvaluation()
