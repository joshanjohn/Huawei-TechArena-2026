"""
Vectorized feature extraction engine for residual slate stacking.
Extracts sequential history repeat dynamics and intra-slate margin interactions.
Follows Clean Code principles, zero-underscore naming convention, and single-technique isolation.
"""

from typing import Tuple
import numpy as np


def extractSequentialHistoryFeatures(
    candidateItems: np.ndarray,
    historyItems: np.ndarray,
    historyLengths: np.ndarray,
    eventTimestamps: np.ndarray,
    historyTimestamps: np.ndarray,
    chunkSize: int = 100000
) -> np.ndarray:
    """
    Extracts high-signal sequential repeat and recency dynamics across slates.
    Returns a (N * 10, 5) float32 array:
      - isRepeat (1.0 if item is anywhere in user history, 0.0 otherwise)
      - repeatCount (frequency of candidate item in history)
      - isLatestRepeat (1.0 if candidate matches the most recent history click)
      - minDeltaHours (elapsed hours since candidate was clicked, clipped to 168h)
      - exponentialDecay (exp(-minDeltaHours / 24.0) for repeat items, 0.0 otherwise)
    """
    totalEvents = len(candidateItems)
    featureChunks = []

    for startIdx in range(0, totalEvents, chunkSize):
        endIdx = min(startIdx + chunkSize, totalEvents)
        batchSize = endIdx - startIdx

        # Candidate items: (B, 10, 1), History items: (B, 1, 20)
        candSub = candidateItems[startIdx:endIdx, :, None]
        histSub = historyItems[startIdx:endIdx, None, :]
        matchMatrix = (candSub == histSub) & (histSub > 0)

        isRepeat = matchMatrix.any(axis=2).astype(np.float32)
        repeatCount = matchMatrix.sum(axis=2).astype(np.float32)

        # Identify the most recent history item
        batchHistoryLengths = historyLengths[startIdx:endIdx]
        latestHistoryItem = np.zeros(batchSize, dtype=np.int32)
        hasHistoryMask = batchHistoryLengths > 0
        latestHistoryItem[hasHistoryMask] = historyItems[startIdx:endIdx][
            hasHistoryMask, batchHistoryLengths[hasHistoryMask] - 1
        ]
        isLatestRepeat = (candidateItems[startIdx:endIdx] == latestHistoryItem[:, None]).astype(np.float32)

        # Elapsed time deltas in hours
        tsEvent = eventTimestamps[startIdx:endIdx, None, None]
        tsHistory = historyTimestamps[startIdx:endIdx, None, :]
        deltaSeconds = np.where(matchMatrix, tsEvent - tsHistory, 9999999.0)
        minDeltaHours = (np.min(deltaSeconds, axis=2) / 3600.0).astype(np.float32)
        clippedDeltaHours = np.clip(minDeltaHours, 0.0, 168.0)
        exponentialDecay = np.where(isRepeat > 0, np.exp(-clippedDeltaHours / 24.0), 0.0).astype(np.float32)

        chunkMatrix = np.stack([
            isRepeat.ravel(),
            repeatCount.ravel(),
            isLatestRepeat.ravel(),
            clippedDeltaHours.ravel(),
            exponentialDecay.ravel()
        ], axis=1)
        featureChunks.append(chunkMatrix)

    return np.concatenate(featureChunks, axis=0).astype(np.float32)


def extractSlateMarginFeatures(anchorProbabilities: np.ndarray) -> np.ndarray:
    """
    Computes intra-slate competition and margin discrimination features.
    Returns a (N * 10, 7) float32 array:
      - anchorProbability
      - slateMax (highest predicted probability in the slate)
      - slateMean (average predicted probability in the slate)
      - slateStd (standard deviation of predicted probabilities)
      - marginToMax (slateMax - anchorProbability)
      - marginRunnerUp (difference between 1st and 2nd highest in slate)
      - rankInSlate (normalized candidate rank from 0.0 to 1.0)
    """
    slates = anchorProbabilities.reshape(-1, 10)
    slateMax = np.max(slates, axis=1, keepdims=True)
    slateMean = np.mean(slates, axis=1, keepdims=True)
    slateStd = np.std(slates, axis=1, keepdims=True)
    marginToMax = slateMax - slates

    sortedSlates = np.sort(slates, axis=1)
    runnerUpMargin = np.repeat(sortedSlates[:, -1:] - sortedSlates[:, -2:-1], 10, axis=1)
    normalizedRanks = np.argsort(np.argsort(-slates, axis=1), axis=1).astype(np.float32) / 9.0

    return np.column_stack([
        anchorProbabilities,
        np.repeat(slateMax, 10),
        np.repeat(slateMean, 10),
        np.repeat(slateStd, 10),
        marginToMax.ravel(),
        runnerUpMargin.ravel(),
        normalizedRanks.ravel()
    ]).astype(np.float32)


def buildResidualFeatureMatrix(
    anchorProbabilities: np.ndarray,
    candidateItems: np.ndarray,
    historyItems: np.ndarray,
    historyLengths: np.ndarray,
    eventTimestamps: np.ndarray,
    historyTimestamps: np.ndarray
) -> np.ndarray:
    """
    Assembles the complete 12-dimensional feature matrix for residual regression.
    """
    slateMatrix = extractSlateMarginFeatures(anchorProbabilities)
    historyMatrix = extractSequentialHistoryFeatures(
        candidateItems,
        historyItems,
        historyLengths,
        eventTimestamps,
        historyTimestamps
    )
    return np.column_stack([slateMatrix, historyMatrix]).astype(np.float32)
