"""Feature engineering pipeline for deep slate choice modeling and gradient boosted ranking.

Computes exposure-corrected latent taste geometries via residual singular value decomposition,
sequential repeat dynamics, time-decay recencies, and intra-slate choice competition features.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from dataConfig import (
    defaultFoldBlend,
    defaultRandomSeed,
    foldImpressionWeight,
    impressionCap,
    itemPrior,
    latentDimensions,
    maximumHistoryClicks,
    repeatDamping,
    svdImpressionWeight,
    totalCandidatesPerSlate,
    totalItemCount,
    totalUserCount,
    userPrior,
)


@dataclass
class LatentTasteModel:
    """Encapsulates latent user-item preference representations."""
    itemEmbeddings: np.ndarray        # (totalItemCount, latentDimensions)
    userDirectEmbeddings: np.ndarray  # (totalUserCount, latentDimensions)
    userFoldedEmbeddings: np.ndarray  # (totalUserCount, latentDimensions)


def normalizeRows(matrix: np.ndarray) -> np.ndarray:
    """Normalizes each row of a matrix to unit L2 norm."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-8)


class LatentTasteEngine:
    """Builds orthogonal latent taste representations from exposure-corrected interaction graphs."""

    def __init__(self, dimensions: int = latentDimensions, seed: int = defaultRandomSeed):
        self.dimensions = dimensions
        self.seed = seed

    def fitFromClicks(
        self,
        eventUsers: np.ndarray,
        candidateSlates: np.ndarray,
        historyItems: np.ndarray,
        explicitClicks: Optional[np.ndarray] = None,
    ) -> LatentTasteModel:
        """Computes exposure-corrected singular value decomposition on residual interaction matrices."""
        numEvents = len(eventUsers)

        # 1. Collect all positive clicks (labels and warm-up sequential history)
        positiveUsersList = []
        positiveItemsList = []

        if explicitClicks is not None:
            clickedMask = explicitClicks > 0
            for slateIndex in range(totalCandidatesPerSlate):
                colMask = clickedMask[:, slateIndex]
                positiveUsersList.append(eventUsers[colMask])
                positiveItemsList.append(candidateSlates[colMask, slateIndex])

        # Warm-up clicks from user history
        validHistoryMask = historyItems >= 0
        expandedUsers = np.repeat(eventUsers[:, None], maximumHistoryClicks, axis=1)
        positiveUsersList.append(expandedUsers[validHistoryMask])
        positiveItemsList.append(historyItems[validHistoryMask])

        allPositiveUsers = np.concatenate(positiveUsersList).astype(np.int64)
        allPositiveItems = np.concatenate(positiveItemsList).astype(np.int64)

        # Build sparse positive interaction matrix with repeat damping
        positives = sp.coo_matrix(
            (np.ones(len(allPositiveUsers), dtype=np.float32), (allPositiveUsers, allPositiveItems)),
            shape=(totalUserCount, totalItemCount),
        ).tocsr()
        positives.data = 1.0 + repeatDamping * np.log(positives.data)

        # 2. Build sparse candidate impression matrix with frequency capping
        impressionUsers = np.repeat(eventUsers, totalCandidatesPerSlate).astype(np.int64)
        impressionItems = candidateSlates.ravel().astype(np.int64)

        impressions = sp.coo_matrix(
            (np.ones(len(impressionUsers), dtype=np.float32), (impressionUsers, impressionItems)),
            shape=(totalUserCount, totalItemCount),
        ).tocsr()
        impressions.data = np.minimum(impressions.data, impressionCap)

        # 3. Prior-scaled exposure-corrected residual matrix
        userSum = np.asarray(positives.sum(axis=1)).ravel()
        itemSum = np.asarray(positives.sum(axis=0)).ravel()

        userScale = 1.0 / np.sqrt(userSum + userPrior)
        itemScale = 1.0 / np.sqrt(itemSum + itemPrior)

        residualMatrix = positives - svdImpressionWeight * impressions
        normalizedMatrix = sp.diags(userScale) @ residualMatrix @ sp.diags(itemScale)

        # 4. Truncated SVD decomposition
        rng = np.random.default_rng(self.seed)
        startVector = rng.standard_normal(min(normalizedMatrix.shape))
        userVectors, singularValues, itemVectorsT = svds(
            normalizedMatrix.astype(np.float64),
            k=self.dimensions,
            v0=startVector,
        )

        itemEmbeddings = normalizeRows(itemVectorsT.T.astype(np.float32))
        userDirectEmbeddings = normalizeRows(userVectors.astype(np.float32))

        # Folded representation from positive interactions minus fold impressions
        foldedEvidence = positives - foldImpressionWeight * impressions
        userFoldedEmbeddings = normalizeRows((foldedEvidence @ itemEmbeddings).astype(np.float32))

        return LatentTasteModel(
            itemEmbeddings=itemEmbeddings,
            userDirectEmbeddings=userDirectEmbeddings,
            userFoldedEmbeddings=userFoldedEmbeddings,
        )


class SlateFeatureExtractor:
    """Extracts high-order intra-slate, sequential repeat, and interaction features."""

    def __init__(self, latentModel: LatentTasteModel, foldBlend: float = defaultFoldBlend):
        self.latentModel = latentModel
        self.foldBlend = foldBlend

    def extractFeatures(
        self,
        eventUsers: np.ndarray,
        candidateSlates: np.ndarray,
        historyItems: np.ndarray,
        historyTimestamps: np.ndarray,
        eventTimestamps: np.ndarray,
        historyLengths: np.ndarray,
        sampleLimit: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Extracts dense tabular features across candidate slates."""
        numEvents = len(eventUsers) if sampleLimit is None else min(len(eventUsers), sampleLimit)
        activeUsers = eventUsers[:numEvents]
        activeCandidates = candidateSlates[:numEvents]
        activeHistory = historyItems[:numEvents]
        activeHistoryTs = historyTimestamps[:numEvents]
        activeTs = eventTimestamps[:numEvents]
        activeLengths = historyLengths[:numEvents]

        # 1. User and candidate latent vectors
        candidateVectors = self.latentModel.itemEmbeddings[activeCandidates]  # (E, 10, d)
        userDirect = self.latentModel.userDirectEmbeddings[activeUsers]       # (E, d)
        userFolded = self.latentModel.userFoldedEmbeddings[activeUsers]       # (E, d)
        userBlend = (1.0 - self.foldBlend) * userDirect + self.foldBlend * userFolded

        # 2. Cosine similarity representations
        cosineScores = np.einsum("ed,esd->es", userBlend, candidateVectors).astype(np.float32)
        dirCosineScores = np.einsum("ed,esd->es", userDirect, candidateVectors).astype(np.float32)
        foldCosineScores = np.einsum("ed,esd->es", userFolded, candidateVectors).astype(np.float32)
        userNorm = np.repeat(np.linalg.norm(userBlend, axis=1, keepdims=True), totalCandidatesPerSlate, axis=1).astype(np.float32)

        # 3. Sequential repeat dynamics
        isRepeat = np.zeros((numEvents, totalCandidatesPerSlate), dtype=np.float32)
        repeatCount = np.zeros((numEvents, totalCandidatesPerSlate), dtype=np.float32)
        recencyHours = np.full((numEvents, totalCandidatesPerSlate), 999.0, dtype=np.float32)
        recencyDecay = np.zeros((numEvents, totalCandidatesPerSlate), dtype=np.float32)
        isLastRepeat = np.zeros((numEvents, totalCandidatesPerSlate), dtype=np.float32)

        for slotIndex in range(totalCandidatesPerSlate):
            candidateCol = activeCandidates[:, slotIndex:slotIndex + 1]
            matches = (activeHistory == candidateCol) & (candidateCol >= 0)
            isRepeat[:, slotIndex] = matches.any(axis=1).astype(np.float32)
            repeatCount[:, slotIndex] = matches.sum(axis=1).astype(np.float32)

            repeatIndices = np.nonzero(isRepeat[:, slotIndex] > 0)[0]
            for eventIdx in repeatIndices:
                matchingSlots = np.nonzero(activeHistory[eventIdx] == activeCandidates[eventIdx, slotIndex])[0]
                mostRecentSlot = matchingSlots[-1]
                clickTimestamp = activeHistoryTs[eventIdx, mostRecentSlot]
                currentTimestamp = activeTs[eventIdx]
                elapsedHours = max(0.0, float(currentTimestamp - clickTimestamp) / 3600.0)
                recencyHours[eventIdx, slotIndex] = elapsedHours
                recencyDecay[eventIdx, slotIndex] = float(np.exp(-elapsedHours / 24.0))

                length = activeLengths[eventIdx]
                if length > 0 and mostRecentSlot == (length - 1):
                    isLastRepeat[eventIdx, slotIndex] = 1.0

        # 4. Intra-slate competition features
        slateMean = cosineScores.mean(axis=1, keepdims=True)
        slateMax = cosineScores.max(axis=1, keepdims=True)
        slateMin = cosineScores.min(axis=1, keepdims=True)
        slateSpread = np.maximum(slateMax - slateMin, 1e-6)

        diffFromMean = cosineScores - slateMean
        diffFromMax = cosineScores - slateMax
        slateZScore = (cosineScores - slateMean) / np.maximum(cosineScores.std(axis=1, keepdims=True), 1e-6)

        # Candidate intra-slate rank (0 = best candidate in slate, 9 = lowest)
        sortedIndices = np.argsort(-cosineScores, axis=1)
        candidateRanks = np.zeros_like(cosineScores)
        for slateSlot in range(totalCandidatesPerSlate):
            candidateRanks[np.arange(numEvents), sortedIndices[:, slateSlot]] = slateSlot

        # Multi-temperature choice softmax probabilities
        expSharp = np.exp(12.0 * diffFromMax)
        choiceSoftmaxSharp = expSharp / np.maximum(expSharp.sum(axis=1, keepdims=True), 1e-6)

        expSmooth = np.exp(6.0 * diffFromMax)
        choiceSoftmaxSmooth = expSmooth / np.maximum(expSmooth.sum(axis=1, keepdims=True), 1e-6)

        # Runner up margin (top candidate margin over second candidate)
        sortedScores = np.sort(cosineScores, axis=1)
        runnerUpMargin = np.repeat(sortedScores[:, -1:] - sortedScores[:, -2:-1], totalCandidatesPerSlate, axis=1)

        # 5. Coordinate-wise products across top 6 latent dimensions
        coordProducts = (userBlend[:, None, :6] * candidateVectors[:, :, :6]).astype(np.float32)

        # Assemble tabular feature matrices
        featureList = [
            cosineScores[..., None],
            dirCosineScores[..., None],
            foldCosineScores[..., None],
            userNorm[..., None],
            isRepeat[..., None],
            repeatCount[..., None],
            recencyDecay[..., None],
            isLastRepeat[..., None],
            diffFromMean[..., None],
            diffFromMax[..., None],
            slateZScore[..., None],
            candidateRanks[..., None],
            choiceSoftmaxSharp[..., None],
            choiceSoftmaxSmooth[..., None],
            runnerUpMargin[..., None],
            np.repeat(slateMean, totalCandidatesPerSlate, axis=1)[..., None],
            np.repeat(slateSpread, totalCandidatesPerSlate, axis=1)[..., None],
            coordProducts,
        ]

        featureNames = [
            "cosineScore",
            "dirCosineScore",
            "foldCosineScore",
            "userNorm",
            "isRepeat",
            "repeatCount",
            "recencyDecay",
            "isLastRepeat",
            "diffFromMean",
            "diffFromMax",
            "slateZScore",
            "candidateRank",
            "choiceSoftmaxSharp",
            "choiceSoftmaxSmooth",
            "runnerUpMargin",
            "slateMean",
            "slateSpread",
            "coordProd0",
            "coordProd1",
            "coordProd2",
            "coordProd3",
            "coordProd4",
            "coordProd5",
        ]

        concatenatedFeatures = np.concatenate(featureList, axis=-1)
        flatFeatures = concatenatedFeatures.reshape(numEvents * totalCandidatesPerSlate, -1)
        return flatFeatures, featureNames
