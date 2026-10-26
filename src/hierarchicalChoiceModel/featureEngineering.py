import numpy as np
from commonConfig import totalUniqueItems, totalUniqueUsers

def computeEmpiricalSmoothedStatistics(trainEventIndices, candidateItems, clickLabels, trainDict):
    allTrainCandidates = candidateItems[trainEventIndices].ravel()
    allTrainLabels = clickLabels[trainEventIndices].ravel()
    trainUsers = trainDict["e_user"][trainEventIndices]
    
    itemImpressions = np.bincount(allTrainCandidates, minlength=totalUniqueItems).astype(np.float32)
    itemClicks = np.bincount(allTrainCandidates, weights=allTrainLabels, minlength=totalUniqueItems).astype(np.float32)
    
    globalCtr = float(np.sum(itemClicks)) / float(max(1.0, np.sum(itemImpressions)))
    smoothingFactor = 25.0
    itemSmoothedCtr = (itemClicks + smoothingFactor * globalCtr) / (itemImpressions + smoothingFactor)
    
    userEvents = np.bincount(trainUsers, minlength=totalUniqueUsers).astype(np.float32)
    userClicks = np.bincount(trainUsers, weights=clickLabels[trainEventIndices].sum(axis=1), minlength=totalUniqueUsers).astype(np.float32)
    
    userPriorClickRate = float(np.sum(userClicks)) / float(max(1.0, np.sum(userEvents)))
    userSmoothingFactor = 5.0
    userSmoothedRate = (userClicks + userSmoothingFactor * userPriorClickRate) / (userEvents + userSmoothingFactor)
    
    return {
        "itemSmoothedCtr": itemSmoothedCtr,
        "itemImpressions": itemImpressions,
        "userSmoothedRate": userSmoothedRate,
        "userEvents": userEvents,
    }

def extractTabularFeatures(
    eventIndices,
    candidateSlate,
    userEmbeddings,
    itemEmbeddings,
    itemBiases,
    nullBiases,
    icaComponents,
    statisticsDict,
    graphPropagationTensors,
    targetDataset,
):
    numEvents = len(eventIndices)
    users = targetDataset["e_user"][eventIndices]
    timestamps = targetDataset["e_ts"][eventIndices]
    historyLengths = targetDataset["e_hlen"][eventIndices].astype(int)
    historyItems = targetDataset["e_hitem"][eventIndices]
    historyTimestamps = targetDataset["e_hts"][eventIndices]
    
    # 1. Base Latent Utilities
    uVecs = userEmbeddings[users]
    cVecs = itemEmbeddings[candidateSlate]
    candBiases = itemBiases[candidateSlate]
    userNulls = nullBiases[users]
    
    rawLogits = np.einsum("ed,ecd->ec", uVecs, cVecs) + candBiases
    allLogits = np.concatenate([rawLogits, userNulls[:, None]], axis=1)
    allLogitsShifted = allLogits - allLogits.max(axis=1, keepdims=True)
    expScores = np.exp(allLogitsShifted)
    choiceProbabilities = expScores[:, :10] / expScores.sum(axis=1, keepdims=True)
    
    # Slate contrasts
    maxLogit = rawLogits.max(axis=1, keepdims=True)
    meanLogit = rawLogits.mean(axis=1, keepdims=True)
    minLogit = rawLogits.min(axis=1, keepdims=True)
    spreadLogit = maxLogit - minLogit
    diffFromMax = rawLogits - maxLogit
    diffFromMean = rawLogits - meanLogit
    slateRanks = (9 - np.argsort(np.argsort(rawLogits, axis=1), axis=1)).astype(np.float32)
    
    sortedProbs = np.sort(choiceProbabilities, axis=1)
    runnerUpProbs = sortedProbs[:, -2:-1]
    marginOverRunnerUp = choiceProbabilities - runnerUpProbs
    
    # 2. History Dynamics
    inHistory = np.zeros((numEvents, 10), dtype=np.float32)
    repeatCounts = np.zeros((numEvents, 10), dtype=np.float32)
    recencySteps = np.full((numEvents, 10), 99.0, dtype=np.float32)
    timeSinceCandClick = np.full((numEvents, 10), -1.0, dtype=np.float32)
    
    for e in range(numEvents):
        length = historyLengths[e]
        if length > 0:
            seq = historyItems[e, :length]
            seqTs = historyTimestamps[e, :length]
            for c in range(10):
                cand = candidateSlate[e, c]
                matches = np.where(seq == cand)[0]
                if len(matches) > 0:
                    inHistory[e, c] = 1.0
                    repeatCounts[e, c] = float(len(matches))
                    lastPos = matches[-1]
                    recencySteps[e, c] = float(length - 1 - lastPos)
                    timeSinceCandClick[e, c] = np.log1p(max(0.0, float(timestamps[e] - seqTs[lastPos])) / 60.0)
                    
    # History Centroid and Last Item Cosine
    itemNorms = np.linalg.norm(itemEmbeddings, axis=1, keepdims=True) + 1e-9
    normalizedItemVecs = itemEmbeddings / itemNorms
    
    historyCentroids = np.zeros((numEvents, 14), dtype=np.float32)
    lastItemVectors = np.zeros((numEvents, 14), dtype=np.float32)
    for e in range(numEvents):
        length = historyLengths[e]
        if length > 0:
            centroid = normalizedItemVecs[historyItems[e, :length]].mean(axis=0)
            historyCentroids[e] = centroid / (np.linalg.norm(centroid) + 1e-9)
            lastItemVectors[e] = normalizedItemVecs[historyItems[e, length - 1]]
            
    candNorms = normalizedItemVecs[candidateSlate]
    cosHistoryCentroid = np.einsum("ecd,ed->ec", candNorms, historyCentroids)
    cosHistoryCentroid = np.where(historyLengths[:, None] > 0, cosHistoryCentroid, -2.0)
    
    cosLastItem = np.einsum("ecd,ed->ec", candNorms, lastItemVectors)
    cosLastItem = np.where(historyLengths[:, None] > 0, cosLastItem, -2.0)
    
    gapLastClick = np.where(
        historyLengths > 0,
        np.log1p(np.maximum(0, timestamps - historyTimestamps[np.arange(numEvents), np.maximum(historyLengths - 1, 0)]) / 60.0),
        -1.0,
    ).astype(np.float32)
    
    # 3. Ideal-Point Metric & ICA Coordinates
    diffVectors = uVecs[:, None, :] - cVecs
    euclideanDistance = np.linalg.norm(diffVectors, axis=-1)
    
    uIca = uVecs @ icaComponents.T
    vIca = cVecs @ icaComponents.T
    icaSquaredDistance = (uIca[:, None, :] - vIca) ** 2
    
    # 4. Bipartite Graph Features
    iv = graphPropagationTensors["itemDirectTaste"][candidateSlate]
    uv = graphPropagationTensors["userDirectTaste"][users]
    inc = graphPropagationTensors["negativeExposureTaste"][candidateSlate]
    itemLogClicks = graphPropagationTensors["itemLogClicks"][candidateSlate]
    
    userDotItemDirect = np.einsum("ed,ecd->ec", uVecs, iv)
    userDirectDotItem = np.einsum("ed,ecd->ec", uv, cVecs)
    userDotNegativeExposure = np.einsum("ed,ecd->ec", uVecs, inc)
    
    # 5. Empirical Target Encodings
    itemSmoothedCtr = statisticsDict["itemSmoothedCtr"][candidateSlate]
    itemLogImpressions = np.log1p(statisticsDict["itemImpressions"][candidateSlate])
    userSmoothedRate = np.repeat(statisticsDict["userSmoothedRate"][users, None], 10, axis=1)
    userLogEvents = np.repeat(np.log1p(statisticsDict["userEvents"][users, None]), 10, axis=1)
    
    # Pack features into matrix (numEvents * 10, numFeatures)
    featureList = [
        rawLogits.ravel(),
        choiceProbabilities.ravel(),
        diffFromMax.ravel(),
        diffFromMean.ravel(),
        marginOverRunnerUp.ravel(),
        slateRanks.ravel(),
        np.repeat(maxLogit, 10, axis=1).ravel(),
        np.repeat(meanLogit, 10, axis=1).ravel(),
        np.repeat(spreadLogit, 10, axis=1).ravel(),
        np.repeat(userNulls[:, None], 10, axis=1).ravel(),
        candBiases.ravel(),
        euclideanDistance.ravel(),
        inHistory.ravel(),
        repeatCounts.ravel(),
        recencySteps.ravel(),
        timeSinceCandClick.ravel(),
        np.repeat(gapLastClick[:, None], 10, axis=1).ravel(),
        np.repeat((historyLengths[:, None] / 20.0), 10, axis=1).ravel(),
        cosHistoryCentroid.ravel(),
        cosLastItem.ravel(),
        userDotItemDirect.ravel(),
        userDirectDotItem.ravel(),
        userDotNegativeExposure.ravel(),
        itemLogClicks.ravel(),
        itemSmoothedCtr.ravel(),
        itemLogImpressions.ravel(),
        userSmoothedRate.ravel(),
        userLogEvents.ravel(),
    ]
    
    # Append top 6 ICA squared distance components
    for comp in range(min(6, icaSquaredDistance.shape[-1])):
        featureList.append(icaSquaredDistance[:, :, comp].ravel())
        
    featureMatrix = np.column_stack(featureList).astype(np.float32)
    return featureMatrix
