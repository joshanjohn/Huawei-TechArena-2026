import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import FastICA
from commonConfig import (
    trainDict,
    candidateItems,
    clickLabels,
    totalUsers,
    totalItems,
    baseTimestamp,
    secondsPerDay,
    fetchAllClicks,
)


def computePriorExposureSequence(eventIndices, candidateSlate, referenceIndices, targetDataset=None):
    targetDict = targetDataset if targetDataset is not None else trainDict
    referenceUsers = np.repeat(trainDict["e_user"][referenceIndices], 10).astype(np.int64)
    referenceTimestamps = np.repeat(trainDict["e_ts"][referenceIndices], 10)
    referenceItems = candidateItems[referenceIndices].ravel()
    referenceClicks = clickLabels[referenceIndices].ravel()

    referenceKeys = referenceUsers * totalItems + referenceItems
    sortOrder = np.lexsort((referenceTimestamps, referenceKeys))

    sortedKeys = referenceKeys[sortOrder]
    sortedTimestamps = referenceTimestamps[sortOrder]
    cumulativeClicks = np.r_[0, np.cumsum(referenceClicks[sortOrder])]

    queryUsers = np.repeat(targetDict["e_user"][eventIndices], 10).astype(np.int64)
    queryTimestamps = np.repeat(targetDict["e_ts"][eventIndices], 10)
    queryItems = candidateSlate.ravel()
    queryKeys = queryUsers * totalItems + queryItems

    lowerBounds = np.searchsorted(sortedKeys, queryKeys, "left")
    upperBounds = np.searchsorted(sortedKeys, queryKeys, "right")

    combinedSearchKeys = sortedKeys.astype(np.float64) * 1e10 + sortedTimestamps
    querySearchKeys = queryKeys.astype(np.float64) * 1e10 + queryTimestamps

    timeFilteredUpper = np.searchsorted(combinedSearchKeys, querySearchKeys, "left")
    timeFilteredUpper = np.clip(timeFilteredUpper, lowerBounds, upperBounds)

    priorImpressionCounts = (timeFilteredUpper - lowerBounds).reshape(candidateSlate.shape)
    priorClickCounts = (cumulativeClicks[timeFilteredUpper] - cumulativeClicks[lowerBounds]).reshape(candidateSlate.shape)

    return priorImpressionCounts, priorClickCounts


def computeIcaProjection(itemEmbeddings, randomSeed=0):
    allClicks = fetchAllClicks()
    itemClickFrequencies = np.bincount(allClicks[:, 1], minlength=totalItems)
    frequentItemsMask = itemClickFrequencies >= np.percentile(itemClickFrequencies, 90)

    icaTransformer = FastICA(n_components=itemEmbeddings.shape[1], random_state=randomSeed, max_iter=3000)
    icaTransformer.fit(itemEmbeddings[frequentItemsMask])
    icaComponents = icaTransformer.components_
    normalizedComponents = icaComponents / (np.linalg.norm(icaComponents, axis=1, keepdims=True) + 1e-9)
    return normalizedComponents


def extractAdvancedFeatures(
    eventIndices,
    candidateSlate,
    userEmbeddings,
    itemEmbeddings,
    itemBiases,
    nullBiases,
    icaComponents,
    referenceEventIndices,
    cutoffTimestamp,
    targetDataset=None,
):
    targetDict = targetDataset if targetDataset is not None else trainDict

    users = targetDict["e_user"][eventIndices]
    historyItems = targetDict["e_hitem"][eventIndices]
    historyTimestamps = targetDict["e_hts"][eventIndices]
    historyLengths = targetDict["e_hlen"][eventIndices].astype(int)
    eventTimestamps = targetDict["e_ts"][eventIndices]

    isUserInEmbeddings = users < len(userEmbeddings)
    safeUserIndices = np.where(isUserInEmbeddings, users, 0)
    userVectors = userEmbeddings[safeUserIndices]

    hasHistory = historyItems >= 0
    safeHistoryItems = np.where(hasHistory, historyItems, 0)
    normalizedItemEmbeddings = itemEmbeddings / (np.linalg.norm(itemEmbeddings, axis=1, keepdims=True) + 1e-9)

    foldedUserVectors = (normalizedItemEmbeddings[safeHistoryItems] * hasHistory[..., None]).sum(axis=1)
    foldedUserVectors /= np.maximum(np.linalg.norm(foldedUserVectors, axis=1, keepdims=True), 1e-9)

    userVectors = np.where(isUserInEmbeddings[:, None], userVectors, foldedUserVectors)

    candidateVectors = itemEmbeddings[candidateSlate]
    rawCandidateScores = np.einsum("ed,ecd->ec", userVectors, candidateVectors) + itemBiases[candidateSlate]

    meanNullBias = float(nullBiases.mean())
    userNullLogits = np.where(isUserInEmbeddings, nullBiases[safeUserIndices], meanNullBias)

    combinedLogits = np.concatenate([rawCandidateScores, userNullLogits[:, None]], axis=1)
    combinedLogits -= combinedLogits.max(axis=1, keepdims=True)
    exponentiatedLogits = np.exp(combinedLogits)
    candidateProbabilities = exponentiatedLogits[:, :10] / exponentiatedLogits.sum(axis=1, keepdims=True)

    slateSumProbabilities = candidateProbabilities.sum(axis=1, keepdims=True)
    relativeProbabilities = candidateProbabilities / np.maximum(slateSumProbabilities, 1e-9)

    maxScores = rawCandidateScores.max(axis=1, keepdims=True)
    marginToMax = rawCandidateScores - maxScores

    sortedScores = np.sort(rawCandidateScores, axis=1)
    topScore = sortedScores[:, -1:]
    secondScore = sortedScores[:, -2:-1]

    isTopCandidate = rawCandidateScores == topScore
    runnerUpMargin = np.where(isTopCandidate, topScore - secondScore, rawCandidateScores - topScore)

    slateMeanScore = rawCandidateScores.mean(axis=1, keepdims=True)
    slateSpread = rawCandidateScores.std(axis=1, keepdims=True)
    candidateZScore = (rawCandidateScores - slateMeanScore) / (slateSpread + 1e-6)

    safeProbabilities = np.clip(relativeProbabilities, 1e-9, 1.0)
    slateEntropy = -np.sum(safeProbabilities * np.log(safeProbabilities), axis=1, keepdims=True)

    candidateRanks = (-rawCandidateScores).argsort(axis=1).argsort(axis=1)

    historyCosine = np.where(
        historyLengths[:, None] > 0,
        np.einsum("ecd,ed->ec", normalizedItemEmbeddings[candidateSlate], foldedUserVectors),
        -1.0,
    )

    isItemInHistory = (candidateSlate[:, :, None] == historyItems[:, None, :])
    repeatCounts = isItemInHistory.sum(axis=2)

    lastOccurrenceIndex = np.where(isItemInHistory, np.arange(20)[None, None, :], -1).max(axis=2)
    candidatePositionFromEnd = np.where(lastOccurrenceIndex >= 0, historyLengths[:, None] - lastOccurrenceIndex, 99)

    timeGapsSeconds = np.maximum(
        eventTimestamps[:, None, None] - np.where(isItemInHistory, historyTimestamps[:, None, :], 0),
        0,
    )
    timeGapsHours = timeGapsSeconds / 3600.0
    recencyWeightedRepeat = np.where(isItemInHistory, 1.0 / (1.0 + timeGapsHours), 0.0).sum(axis=2)

    priorImpressions, priorClicks = computePriorExposureSequence(
        eventIndices, candidateSlate, referenceEventIndices, targetDataset=targetDataset
    )

    globalItemImpressions = np.bincount(candidateItems.ravel(), minlength=totalItems)
    itemImpressionVolume = np.log1p(globalItemImpressions[candidateSlate])

    referenceUserEvents = np.bincount(trainDict["e_user"][referenceEventIndices], minlength=totalUsers)
    referenceUserClicks = np.bincount(
        trainDict["e_user"][referenceEventIndices],
        clickLabels[referenceEventIndices].sum(axis=1),
        minlength=totalUsers,
    )
    safeUserCtrIndices = np.clip(users, 0, totalUsers - 1)
    userHistoricalCtr = (referenceUserClicks[safeUserCtrIndices] + 3.15) / (referenceUserEvents[safeUserCtrIndices] + 5.0)

    alignedUserIca = userVectors @ np.linalg.pinv(icaComponents)
    alignedCandidateIca = candidateVectors @ icaComponents.T
    coordinateInteractions = alignedUserIca[:, None, :] * alignedCandidateIca

    featureDictionary = {
        "candidateProbability": candidateProbabilities,
        "rawScore": rawCandidateScores,
        "marginToMax": marginToMax,
        "runnerUpMargin": runnerUpMargin,
        "candidateZScore": candidateZScore,
        "candidateRank": candidateRanks,
        "relativeProbability": relativeProbabilities,
        "slateSumProb": np.repeat(slateSumProbabilities, 10, axis=1),
        "slateSpread": np.repeat(slateSpread, 10, axis=1),
        "slateEntropy": np.repeat(slateEntropy, 10, axis=1),
        "userNullLogit": np.repeat(userNullLogits[:, None], 10, axis=1),
        "itemBias": itemBiases[candidateSlate],
        "historyCosine": historyCosine,
        "repeatCount": repeatCounts,
        "candidatePositionFromEnd": candidatePositionFromEnd,
        "recencyWeightedRepeat": recencyWeightedRepeat,
        "historyLength": np.repeat(historyLengths[:, None], 10, axis=1),
        "priorImpressions": priorImpressions,
        "priorClicks": priorClicks,
        "itemImpressionVolume": itemImpressionVolume,
        "userHistoricalCtr": np.repeat(userHistoricalCtr[:, None], 10, axis=1),
    }

    featureList = [np.asarray(featureDictionary[key], dtype=np.float32).reshape(-1, 1) for key in featureDictionary]
    coordinateInteractionFeatures = coordinateInteractions.reshape(-1, coordinateInteractions.shape[-1]).astype(np.float32)
    candidateCoordinateFeatures = alignedCandidateIca.reshape(-1, alignedCandidateIca.shape[-1]).astype(np.float32)

    assembledMatrix = np.concatenate(featureList + [coordinateInteractionFeatures, candidateCoordinateFeatures], axis=1)
    return assembledMatrix
