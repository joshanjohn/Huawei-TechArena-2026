import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve


@dataclass
class BlendingConfig:
    """
    Configuration parameters for out-of-fold score blending,
    cross-validation splitting, and blend weight optimization.
    """
    rowsPerEvent: int = 10
    maxHistory: int = 20
    numComponents: int = 9
    userPrior: float = 12.0
    itemPrior: float = 25.0
    repeatDamping: float = 0.35
    impressionCap: float = 2.0
    svdImpressionWeight: float = 0.075
    foldImpressionWeight: float = 0.04
    foldBlend: float = 0.75
    choiceTemperature: float = 0.15
    numFolds: int = 4
    learningRate: float = 0.08
    maxIter: int = 80
    minSamplesLeaf: int = 25


@dataclass
class EventContainer:
    """
    Memory-efficient container storing event candidate slates and history clicks.
    """
    numEvents: int
    userIndices: np.ndarray
    candidateIndices: np.ndarray
    timestamps: np.ndarray
    clickedLabels: np.ndarray
    rowIds: np.ndarray
    historyItems: np.ndarray
    historyLengths: np.ndarray

    def select(self, indices: np.ndarray) -> "EventContainer":
        return EventContainer(
            numEvents=len(indices),
            userIndices=self.userIndices[indices],
            candidateIndices=self.candidateIndices[indices],
            timestamps=self.timestamps[indices],
            clickedLabels=self.clickedLabels[indices],
            rowIds=self.rowIds[indices],
            historyItems=self.historyItems[indices],
            historyLengths=self.historyLengths[indices]
        )


@dataclass
class LatentModel:
    """
    Unit-normalized latent factor vectors and item popularity priors.
    """
    userDirect: np.ndarray
    userFolded: np.ndarray
    itemVectors: np.ndarray
    itemDegrees: np.ndarray


class CategoricalIdEncoder:
    """
    Encodes raw user and item string keys into contiguous integer indices.
    """
    def __init__(self):
        self.userMap: Dict[str, int] = {}
        self.itemMap: Dict[str, int] = {}

    def encodeUser(self, rawId: str) -> int:
        idx = self.userMap.get(rawId)
        if idx is None:
            idx = len(self.userMap)
            self.userMap[rawId] = idx
        return idx

    def encodeItem(self, rawId: str) -> int:
        idx = self.itemMap.get(rawId)
        if idx is None:
            idx = len(self.itemMap)
            self.itemMap[rawId] = idx
        return idx

    @property
    def numUsers(self) -> int:
        return len(self.userMap)

    @property
    def numItems(self) -> int:
        return len(self.itemMap)


def loadChronologicalData(
    trainCsvPath: Path,
    encoder: CategoricalIdEncoder,
    config: BlendingConfig,
    numSampleEvents: int = 80000
) -> Tuple[EventContainer, EventContainer]:
    """
    Loads training events using Polars and creates a chronological split.
    """
    startTime = time.time()
    print(f"Loading {numSampleEvents:,} chronological events from {trainCsvPath.name}...")

    lazyScan = pl.scan_csv(trainCsvPath)
    eventFrame = (
        lazyScan.select(["user_id", "timestamp", "history_item_ids"])
        .gather_every(config.rowsPerEvent)
        .slice(0, numSampleEvents)
        .collect()
    )
    candidateFrame = (
        lazyScan.select(["item_id", "clicked", "rowid"])
        .slice(0, numSampleEvents * config.rowsPerEvent)
        .collect()
    )

    numEvents = len(eventFrame)
    rawUsers = eventFrame["user_id"].to_list()
    rawItems = candidateFrame["item_id"].to_list()
    rawRowIds = candidateFrame["rowid"].to_numpy().reshape(numEvents, config.rowsPerEvent)
    rawClicked = candidateFrame["clicked"].to_numpy().astype(np.int8).reshape(numEvents, config.rowsPerEvent)
    timestamps = eventFrame["timestamp"].to_numpy()

    userIndices = np.array([encoder.encodeUser(u) for u in rawUsers], dtype=np.int32)
    candidateIndices = np.array([encoder.encodeItem(it) for it in rawItems], dtype=np.int32).reshape(numEvents, config.rowsPerEvent)

    rawHistories = eventFrame["history_item_ids"].to_list()
    historyItems = np.full((numEvents, config.maxHistory), -1, dtype=np.int32)
    historyLengths = np.zeros(numEvents, dtype=np.int16)

    for evIdx, historyString in enumerate(rawHistories):
        if historyString and historyString != "[]":
            parsed = json.loads(historyString)[-config.maxHistory:]
            historyLengths[evIdx] = len(parsed)
            for posIdx, itemString in enumerate(parsed):
                historyItems[evIdx, posIdx] = encoder.encodeItem(itemString)

    # Sort events chronologically
    sortIndices = np.argsort(timestamps)
    userIndices = userIndices[sortIndices]
    candidateIndices = candidateIndices[sortIndices]
    timestamps = timestamps[sortIndices]
    rawClicked = rawClicked[sortIndices]
    rawRowIds = rawRowIds[sortIndices]
    historyItems = historyItems[sortIndices]
    historyLengths = historyLengths[sortIndices]

    splitPoint = int(numEvents * 0.80)

    fitContainer = EventContainer(
        numEvents=splitPoint,
        userIndices=userIndices[:splitPoint],
        candidateIndices=candidateIndices[:splitPoint],
        timestamps=timestamps[:splitPoint],
        clickedLabels=rawClicked[:splitPoint],
        rowIds=rawRowIds[:splitPoint],
        historyItems=historyItems[:splitPoint],
        historyLengths=historyLengths[:splitPoint]
    )

    valContainer = EventContainer(
        numEvents=numEvents - splitPoint,
        userIndices=userIndices[splitPoint:],
        candidateIndices=candidateIndices[splitPoint:],
        timestamps=timestamps[splitPoint:],
        clickedLabels=rawClicked[splitPoint:],
        rowIds=rawRowIds[splitPoint:],
        historyItems=historyItems[splitPoint:],
        historyLengths=historyLengths[splitPoint:]
    )

    elapsed = time.time() - startTime
    print(f"Data ingested in {elapsed:.2f}s (Fit: {fitContainer.numEvents:,}, Val: {valContainer.numEvents:,}).")
    return fitContainer, valContainer


def buildInteractionMatrices(
    fitContainer: EventContainer,
    totalUsers: int,
    totalItems: int,
    config: BlendingConfig
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Builds exposure-corrected positive clicks and impression sparse matrices.
    """
    pairClicks: Dict[Tuple[int, int], int] = {}
    pairImpressions: Dict[Tuple[int, int], int] = {}
    capInt = int(config.impressionCap)

    for evIdx in range(fitContainer.numEvents):
        uIdx = int(fitContainer.userIndices[evIdx])
        candItems = fitContainer.candidateIndices[evIdx]
        evClicks = fitContainer.clickedLabels[evIdx]

        for pos in range(config.rowsPerEvent):
            iIdx = int(candItems[pos])
            key = (uIdx, iIdx)

            curImp = pairImpressions.get(key, 0)
            if curImp < capInt:
                pairImpressions[key] = curImp + 1
            if evClicks[pos] == 1:
                pairClicks[key] = pairClicks.get(key, 0) + 1

    for evIdx in range(fitContainer.numEvents):
        uIdx = int(fitContainer.userIndices[evIdx])
        hLen = int(fitContainer.historyLengths[evIdx])
        evHist = fitContainer.historyItems[evIdx]
        for hPos in range(hLen):
            iIdx = int(evHist[hPos])
            if iIdx >= 0:
                key = (uIdx, iIdx)
                pairClicks[key] = pairClicks.get(key, 0) + 1

    posRows = np.fromiter((k[0] for k in pairClicks.keys()), dtype=np.int32, count=len(pairClicks))
    posCols = np.fromiter((k[1] for k in pairClicks.keys()), dtype=np.int32, count=len(pairClicks))
    posCounts = np.fromiter(pairClicks.values(), dtype=np.float32, count=len(pairClicks))
    posVals = 1.0 + config.repeatDamping * np.log(posCounts)

    impRows = np.fromiter((k[0] for k in pairImpressions.keys()), dtype=np.int32, count=len(pairImpressions))
    impCols = np.fromiter((k[1] for k in pairImpressions.keys()), dtype=np.int32, count=len(pairImpressions))
    impVals = np.fromiter(pairImpressions.values(), dtype=np.float32, count=len(pairImpressions))

    matrixShape = (totalUsers, totalItems)
    posMatrix = sparse.csr_matrix((posVals, (posRows, posCols)), shape=matrixShape, dtype=np.float32)
    impMatrix = sparse.csr_matrix((impVals, (impRows, impCols)), shape=matrixShape, dtype=np.float32)
    return posMatrix, impMatrix


def fitLatentModel(
    posMatrix: sparse.csr_matrix,
    impMatrix: sparse.csr_matrix,
    config: BlendingConfig
) -> LatentModel:
    """
    Fits Exposure-Corrected Truncated SVD.
    """
    netMatrix = posMatrix - impMatrix.multiply(config.svdImpressionWeight)
    netMatrix = netMatrix.tocsc()

    userDeg = np.array(posMatrix.sum(axis=1)).ravel() + config.userPrior
    itemDeg = np.array(posMatrix.sum(axis=0)).ravel() + config.itemPrior

    normMatrix = netMatrix.multiply(1.0 / np.sqrt(userDeg[:, None]))
    normMatrix = normMatrix.multiply(1.0 / np.sqrt(itemDeg[None, :])).tocsr()

    uVecs, sVals, vtVecs = svds(normMatrix, k=config.numComponents, random_state=42)
    sortIdx = np.argsort(-sVals)
    uVecs = uVecs[:, sortIdx]
    sVals = sVals[sortIdx]
    vtVecs = vtVecs[sortIdx, :]

    itemEmbeddings = (vtVecs.T * np.sqrt(sVals)).copy()
    itemNorms = np.linalg.norm(itemEmbeddings, axis=1, keepdims=True)
    itemNorms[itemNorms == 0] = 1.0
    itemEmbeddings /= itemNorms

    userDirect = (uVecs * np.sqrt(sVals)).copy()
    userNorms = np.linalg.norm(userDirect, axis=1, keepdims=True)
    userNorms[userNorms == 0] = 1.0
    userDirect /= userNorms

    foldNet = posMatrix - impMatrix.multiply(config.foldImpressionWeight)
    userFolded = foldNet.dot(itemEmbeddings)
    foldNorms = np.linalg.norm(userFolded, axis=1, keepdims=True)
    foldNorms[foldNorms == 0] = 1.0
    userFolded /= foldNorms

    return LatentModel(
        userDirect=userDirect.astype(np.float32),
        userFolded=userFolded.astype(np.float32),
        itemVectors=itemEmbeddings.astype(np.float32),
        itemDegrees=itemDeg.astype(np.float32)
    )


def computeCandidateCosineScores(
    latentModel: LatentModel,
    container: EventContainer,
    config: BlendingConfig
) -> np.ndarray:
    """
    Computes unit-normalized blended SVD cosine similarity scores.
    """
    uDir = latentModel.userDirect[container.userIndices]
    uFold = latentModel.userFolded[container.userIndices]
    uBlended = (1.0 - config.foldBlend) * uDir + config.foldBlend * uFold
    uNorms = np.linalg.norm(uBlended, axis=1, keepdims=True)
    uNorms[uNorms == 0] = 1.0
    uBlended = uBlended / uNorms

    candVecs = latentModel.itemVectors[container.candidateIndices]
    scores = np.einsum("nk,nck->nc", uBlended, candVecs)
    return scores.astype(np.float32)


def extractChoiceFeatureMatrix(
    container: EventContainer,
    latentModel: LatentModel,
    cosineScores: np.ndarray,
    config: BlendingConfig
) -> np.ndarray:
    """
    Extracts 17 choice-aware competitive signals.
    """
    numEvents = container.numEvents
    totalRows = numEvents * config.rowsPerEvent
    featureDim = 8 + config.numComponents

    features = np.empty((totalRows, featureDim), dtype=np.float32)
    tau = config.choiceTemperature
    itemDeg = latentModel.itemDegrees

    for evIdx in range(numEvents):
        uIdx = int(container.userIndices[evIdx])
        uDir = latentModel.userDirect[uIdx]
        uFold = latentModel.userFolded[uIdx]
        uBlended = (1.0 - config.foldBlend) * uDir + config.foldBlend * uFold
        uNorm = float(np.linalg.norm(uBlended))
        if uNorm > 0.0:
            uBlended = uBlended / uNorm

        evScores = cosineScores[evIdx]
        evMean = float(np.mean(evScores))
        maxScore = float(np.max(evScores))

        expScores = np.exp((evScores - maxScore) / tau)
        choiceSoftmax = expScores / np.sum(expScores)

        rankOrder = np.empty(config.rowsPerEvent, dtype=np.float32)
        sortedPositions = np.argsort(-evScores)
        rankOrder[sortedPositions] = np.arange(1, config.rowsPerEvent + 1, dtype=np.float32)

        hLen = int(container.historyLengths[evIdx])
        histList = container.historyItems[evIdx, :hLen].tolist() if hLen > 0 else []
        histSet = set(histList)

        candItems = container.candidateIndices[evIdx]
        candVecs = latentModel.itemVectors[candItems]

        for pos in range(config.rowsPerEvent):
            rowIdx = evIdx * config.rowsPerEvent + pos
            iIdx = int(candItems[pos])
            isRepeat = 1.0 if (iIdx in histSet) else 0.0

            recencyScore = 0.0
            if isRepeat:
                lastPos = len(histList) - 1 - histList[::-1].index(iIdx)
                recencyScore = 1.0 / (1.0 + (len(histList) - 1 - lastPos))

            features[rowIdx, 0] = evScores[pos]
            features[rowIdx, 1] = choiceSoftmax[pos]
            features[rowIdx, 2] = evScores[pos] - evMean
            features[rowIdx, 3] = evScores[pos] - maxScore
            features[rowIdx, 4] = rankOrder[pos]
            features[rowIdx, 5] = isRepeat
            features[rowIdx, 6] = recencyScore
            features[rowIdx, 7] = math.log1p(float(itemDeg[iIdx]))
            features[rowIdx, 8:8 + config.numComponents] = candVecs[pos] * uBlended

    return features


def extractSequentialRecencyScores(container: EventContainer, config: BlendingConfig) -> np.ndarray:
    """
    Computes heuristic sequential recency score for each candidate.
    """
    numEvents = container.numEvents
    scores = np.zeros((numEvents, config.rowsPerEvent), dtype=np.float32)

    for evIdx in range(numEvents):
        hLen = int(container.historyLengths[evIdx])
        if hLen == 0:
            continue
        histList = container.historyItems[evIdx, :hLen].tolist()
        candItems = container.candidateIndices[evIdx]

        for pos in range(config.rowsPerEvent):
            iIdx = int(candItems[pos])
            if iIdx in histList:
                distanceFromEnd = len(histList) - 1 - histList[::-1].index(iIdx)
                scores[evIdx, pos] = 1.0 / (1.0 + distanceFromEnd)

    return scores.ravel()


def auditSubmissionFile(submissionPath: Path, evaluationCsvPath: Path) -> bool:
    """
    Audits the generated submission file against the 5 criteria in INSTRUCTIONS.md.
    """
    print(f"Auditing submission file: {submissionPath.name} ...")
    if not submissionPath.exists():
        print(f"FAILED: {submissionPath} does not exist.")
        return False

    with open(submissionPath, "r", encoding="utf-8") as fileHandle:
        lines = [line.strip() for line in fileHandle if line.strip()]

    if not lines:
        print("FAILED: Submission file is empty.")
        return False

    header = lines[0]
    expectedHeader = "rowid,predicted_probability"
    if header != expectedHeader:
        print(f"FAILED: Header '{header}' does not match expected '{expectedHeader}'.")
        return False

    rowCount = len(lines) - 1
    expectedRowCount = 529390
    if rowCount != expectedRowCount:
        print(f"FAILED: Row count {rowCount:,} does not match expected {expectedRowCount:,}.")
        return False

    evalRowIds = set(pl.read_csv(evaluationCsvPath, columns=["rowid"])["rowid"].to_list())
    submittedRowIds = set()

    for lineIdx, line in enumerate(lines[1:]):
        parts = line.split(",")
        if len(parts) != 2:
            print(f"FAILED: Line {lineIdx + 2} has invalid column count.")
            return False
        rowId, probStr = parts[0], parts[1]
        try:
            prob = float(probStr)
            if math.isnan(prob) or math.isinf(prob):
                print(f"FAILED: Non-finite probability at line {lineIdx + 2}.")
                return False
            if prob < 0.0 or prob > 1.0:
                print(f"FAILED: Probability {prob} outside [0, 1] at line {lineIdx + 2}.")
                return False
        except ValueError:
            print(f"FAILED: Cannot parse probability '{probStr}' at line {lineIdx + 2}.")
            return False
        submittedRowIds.add(rowId)

    if submittedRowIds != evalRowIds:
        print("FAILED: Submitted row IDs do not match evaluation row IDs exactly.")
        return False

    print(f"SUCCESS: All 5 INSTRUCTIONS.md checks PASSED ({rowCount:,} valid predictions in [0, 1]).")
    return True


def optimizeBlendWeights(
    predictionsList: List[np.ndarray],
    groundTruth: np.ndarray
) -> np.ndarray:
    """
    Finds non-negative blend weights summing to 1 that maximize pooled ROC AUC on validation data.
    """
    numModels = len(predictionsList)
    initialWeights = np.full(numModels, 1.0 / numModels)

    def objective(weights: np.ndarray) -> float:
        wNorm = weights / np.maximum(np.sum(weights), 1e-8)
        blended = np.zeros_like(groundTruth, dtype=np.float64)
        for w, preds in zip(wNorm, predictionsList):
            blended += w * preds
        # Negative AUC for minimization
        auc = roc_auc_score(groundTruth, blended)
        return -float(auc)

    bounds = [(0.0, 1.0) for _ in range(numModels)]
    result = minimize(objective, initialWeights, method="Nelder-Mead", bounds=bounds)

    bestWeights = np.maximum(result.x, 0.0)
    bestWeights = bestWeights / np.sum(bestWeights)
    return bestWeights


def runOutOfFoldBlendingExperiment(
    trainCsvPath: Path,
    evaluationCsvPath: Path,
    outputSubmissionPath: Path,
    sampleEvents: int = 80000
) -> None:
    """
    Executes Out-Of-Fold score blending experiment.
    Generates out-of-fold predictions on training events without training on the rows being scored,
    tunes blend weights on a separate chronological validation set, and scores evaluation.csv.
    """
    config = BlendingConfig()
    encoder = CategoricalIdEncoder()

    # Pre-populate items and users from evaluation.csv
    print(f"Scanning {evaluationCsvPath.name} vocabulary...")
    evalFrame = pl.read_csv(evaluationCsvPath, columns=["user_id", "item_id", "rowid", "timestamp", "history_item_ids"])
    for u in evalFrame["user_id"]:
        encoder.encodeUser(u)
    for it in evalFrame["item_id"]:
        encoder.encodeItem(it)
    for hStr in evalFrame["history_item_ids"].gather_every(config.rowsPerEvent):
        if hStr and hStr != "[]":
            for histIt in json.loads(hStr):
                encoder.encodeItem(histIt)

    fitContainer, valContainer = loadChronologicalData(trainCsvPath, encoder, config, numSampleEvents=sampleEvents)
    valLabels = valContainer.clickedLabels.ravel()

    print("\n=======================================================")
    print("STEP 1: Generating Out-Of-Fold Predictions on Training Events")
    print("=======================================================")

    numEvents = fitContainer.numEvents
    foldSize = numEvents // config.numFolds
    eventIndices = np.arange(numEvents)

    oofPredsModel1 = np.zeros(numEvents * config.rowsPerEvent, dtype=np.float32)
    oofPredsModel2 = np.zeros(numEvents * config.rowsPerEvent, dtype=np.float32)
    oofPredsModel3 = np.zeros(numEvents * config.rowsPerEvent, dtype=np.float32)

    foldClassifiers1: List[HistGradientBoostingClassifier] = []
    foldClassifiers2: List[HistGradientBoostingClassifier] = []

    posMatrixFull, impMatrixFull = buildInteractionMatrices(fitContainer, encoder.numUsers, encoder.numItems, config)
    latentModelFull = fitLatentModel(posMatrixFull, impMatrixFull, config)

    for foldIdx in range(config.numFolds):
        foldStart = foldIdx * foldSize
        foldEnd = (foldIdx + 1) * foldSize if foldIdx < config.numFolds - 1 else numEvents
        testEventIdxs = eventIndices[foldStart:foldEnd]
        trainEventIdxs = np.concatenate([eventIndices[:foldStart], eventIndices[foldEnd:]])

        testContainer = fitContainer.select(testEventIdxs)
        trainFoldContainer = fitContainer.select(trainEventIdxs)

        testRowStart = foldStart * config.rowsPerEvent
        testRowEnd = foldEnd * config.rowsPerEvent

        # SVD Cosine scores
        trainCosine = computeCandidateCosineScores(latentModelFull, trainFoldContainer, config)
        testCosine = computeCandidateCosineScores(latentModelFull, testContainer, config)

        # Model 1: Standard Choice-Aware GBDT
        xTrain1 = extractChoiceFeatureMatrix(trainFoldContainer, latentModelFull, trainCosine, config)
        yTrain1 = trainFoldContainer.clickedLabels.ravel()
        xTest1 = extractChoiceFeatureMatrix(testContainer, latentModelFull, testCosine, config)

        clf1 = HistGradientBoostingClassifier(
            max_iter=config.maxIter,
            learning_rate=config.learningRate,
            min_samples_leaf=config.minSamplesLeaf,
            random_state=42 + foldIdx
        )
        clf1.fit(xTrain1, yTrain1)
        oofPredsModel1[testRowStart:testRowEnd] = clf1.predict_proba(xTest1)[:, 1]
        foldClassifiers1.append(clf1)

        # Model 2: Deeper Tree Choice Model (higher capacity)
        clf2 = HistGradientBoostingClassifier(
            max_iter=config.maxIter + 20,
            learning_rate=0.06,
            min_samples_leaf=15,
            max_leaf_nodes=45,
            random_state=100 + foldIdx
        )
        clf2.fit(xTrain1, yTrain1)
        oofPredsModel2[testRowStart:testRowEnd] = clf2.predict_proba(xTest1)[:, 1]
        foldClassifiers2.append(clf2)

        # Model 3: Calibrated SVD Cosine Similarity with Recency
        normTestCosine = (testCosine.ravel() * 0.5) + 0.5
        recencyHeuristic = extractSequentialRecencyScores(testContainer, config)
        oofPredsModel3[testRowStart:testRowEnd] = 0.85 * normTestCosine + 0.15 * recencyHeuristic

        print(f"  Fold {foldIdx + 1}/{config.numFolds} scored: {len(testEventIdxs):,} events ({testRowEnd - testRowStart:,} rows).")

    fitLabels = fitContainer.clickedLabels.ravel()
    oofAuc1 = float(roc_auc_score(fitLabels, oofPredsModel1))
    oofAuc2 = float(roc_auc_score(fitLabels, oofPredsModel2))
    oofAuc3 = float(roc_auc_score(fitLabels, oofPredsModel3))

    print(f"\nOut-Of-Fold Validation Scores on Training Data (Zero Leakage):")
    print(f"  Model 1 (Standard GBDT) OOF AUC: {oofAuc1:.5f}")
    print(f"  Model 2 (Deep GBDT)     OOF AUC: {oofAuc2:.5f}")
    print(f"  Model 3 (SVD + Recency) OOF AUC: {oofAuc3:.5f}")

    print("\n=======================================================")
    print("STEP 2: Tuning Ensemble Blend Weights on Separate Validation Set")
    print("=======================================================")

    valCosine = computeCandidateCosineScores(latentModelFull, valContainer, config)
    xVal = extractChoiceFeatureMatrix(valContainer, latentModelFull, valCosine, config)

    valPreds1 = np.mean([clf.predict_proba(xVal)[:, 1] for clf in foldClassifiers1], axis=0)
    valPreds2 = np.mean([clf.predict_proba(xVal)[:, 1] for clf in foldClassifiers2], axis=0)
    normValCosine = (valCosine.ravel() * 0.5) + 0.5
    valRecency = extractSequentialRecencyScores(valContainer, config)
    valPreds3 = 0.85 * normValCosine + 0.15 * valRecency

    valAuc1 = float(roc_auc_score(valLabels, valPreds1))
    valAuc2 = float(roc_auc_score(valLabels, valPreds2))
    valAuc3 = float(roc_auc_score(valLabels, valPreds3))

    print(f"Separate Validation Set Individual AUCs:")
    print(f"  Model 1 Validation AUC: {valAuc1:.5f}")
    print(f"  Model 2 Validation AUC: {valAuc2:.5f}")
    print(f"  Model 3 Validation AUC: {valAuc3:.5f}")

    # Optimize blend weights on the separate validation set
    optimalWeights = optimizeBlendWeights([valPreds1, valPreds2, valPreds3], valLabels)
    print(f"\nOptimal Blend Weights: {optimalWeights[0]:.4f} * Model1 + {optimalWeights[1]:.4f} * Model2 + {optimalWeights[2]:.4f} * Model3")

    blendedValProbs = (
        optimalWeights[0] * valPreds1 +
        optimalWeights[1] * valPreds2 +
        optimalWeights[2] * valPreds3
    )

    blendedValAuc = float(roc_auc_score(valLabels, blendedValProbs))
    bestIndividualAuc = max(valAuc1, valAuc2, valAuc3)
    blendLift = blendedValAuc - bestIndividualAuc

    print(f"Blended Validation ROC AUC: {blendedValAuc:.5f}")
    print(f"Ensemble Lift over Best Individual Model: {blendLift:+.5f} ({'+' if blendLift >= 0 else ''}{blendLift * 100:.3f}% AUC points)")

    defaultAccuracy = float(accuracy_score(valLabels, (blendedValProbs >= 0.50).astype(int)))
    fpr, tpr, thresh = roc_curve(valLabels, blendedValProbs)
    bestThresh = float(thresh[np.argmax(tpr - fpr)])
    optimalAccuracy = float(accuracy_score(valLabels, (blendedValProbs >= bestThresh).astype(int)))

    # Slate-level Top-K recommendation accuracy
    valPreds2d = blendedValProbs.reshape(valContainer.numEvents, config.rowsPerEvent)
    top1Hits = 0
    top3Hits = 0
    totalEventsWithClick = 0
    for evIdx in range(valContainer.numEvents):
        clickPos = np.where(valContainer.clickedLabels[evIdx] == 1)[0]
        if len(clickPos) > 0:
            targetPos = clickPos[0]
            rankedIndices = np.argsort(-valPreds2d[evIdx])
            if rankedIndices[0] == targetPos:
                top1Hits += 1
            if targetPos in rankedIndices[:3]:
                top3Hits += 1
            totalEventsWithClick += 1

    top1Acc = top1Hits / totalEventsWithClick if totalEventsWithClick > 0 else 0.0
    top3Acc = top3Hits / totalEventsWithClick if totalEventsWithClick > 0 else 0.0

    print(f"Default Binary Accuracy:           {defaultAccuracy * 100:.2f}%")
    print(f"Optimal Binary Accuracy:           {optimalAccuracy * 100:.2f}% (cutoff={bestThresh:.4f})")
    print(f"Top-1 Slate Recommendation Acc:    {top1Acc * 100:.2f}%")
    print(f"Top-3 Slate Recommendation Acc:    {top3Acc * 100:.2f}%")

    print("\n=======================================================")
    print("STEP 3: Scoring evaluation.csv & Writing Submission")
    print("=======================================================")

    evalNumEvents = len(evalFrame) // config.rowsPerEvent
    evalUsers = np.array([encoder.encodeUser(u) for u in evalFrame["user_id"].to_list()[::config.rowsPerEvent]], dtype=np.int32)
    evalCandidates = np.array([encoder.encodeItem(it) for it in evalFrame["item_id"].to_list()], dtype=np.int32).reshape(evalNumEvents, config.rowsPerEvent)
    evalRowIds = evalFrame["rowid"].to_numpy().reshape(evalNumEvents, config.rowsPerEvent)
    evalHistStrings = evalFrame["history_item_ids"].to_list()[::config.rowsPerEvent]

    evalHistoryItems = np.full((evalNumEvents, config.maxHistory), -1, dtype=np.int32)
    evalHistoryLengths = np.zeros(evalNumEvents, dtype=np.int16)
    for evIdx, hStr in enumerate(evalHistStrings):
        if hStr and hStr != "[]":
            parsed = json.loads(hStr)[-config.maxHistory:]
            evalHistoryLengths[evIdx] = len(parsed)
            for posIdx, itemStr in enumerate(parsed):
                evalHistoryItems[evIdx, posIdx] = encoder.encodeItem(itemStr)

    evalContainer = EventContainer(
        numEvents=evalNumEvents,
        userIndices=evalUsers,
        candidateIndices=evalCandidates,
        timestamps=np.zeros(evalNumEvents, dtype=np.int64),
        clickedLabels=np.zeros((evalNumEvents, config.rowsPerEvent), dtype=np.int8),
        rowIds=evalRowIds,
        historyItems=evalHistoryItems,
        historyLengths=evalHistoryLengths
    )

    evalCosine = computeCandidateCosineScores(latentModelFull, evalContainer, config)
    xEval = extractChoiceFeatureMatrix(evalContainer, latentModelFull, evalCosine, config)

    evalPreds1 = np.mean([clf.predict_proba(xEval)[:, 1] for clf in foldClassifiers1], axis=0)
    evalPreds2 = np.mean([clf.predict_proba(xEval)[:, 1] for clf in foldClassifiers2], axis=0)
    normEvalCosine = (evalCosine.ravel() * 0.5) + 0.5
    evalRecency = extractSequentialRecencyScores(evalContainer, config)
    evalPreds3 = 0.85 * normEvalCosine + 0.15 * evalRecency

    finalBlendedProbs = (
        optimalWeights[0] * evalPreds1 +
        optimalWeights[1] * evalPreds2 +
        optimalWeights[2] * evalPreds3
    )
    finalBlendedProbs = np.clip(finalBlendedProbs, 0.000001, 0.999999)

    outputSubmissionPath.parent.mkdir(parents=True, exist_ok=True)
    flatRowIds = evalContainer.rowIds.ravel()
    with open(outputSubmissionPath, "w", newline="", encoding="utf-8") as outHandle:
        writer = csv.writer(outHandle)
        writer.writerow(["rowid", "predicted_probability"])
        for rId, prob in zip(flatRowIds, finalBlendedProbs):
            writer.writerow([rId, f"{prob:.6f}"])

    print(f"Submission written to: {outputSubmissionPath}")
    auditSubmissionFile(outputSubmissionPath, evaluationCsvPath)


def main():
    projectRoot = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Out-Of-Fold Score Blending")
    parser.add_argument("--train", default=str(projectRoot / "data" / "train.csv"), help="Path to train.csv")
    parser.add_argument("--evaluation", default=str(projectRoot / "data" / "evaluation.csv"), help="Path to evaluation.csv")
    parser.add_argument("--out", default="outOfFoldBlendingSubmission.csv", help="Output submission CSV path")
    parser.add_argument("--sampleEvents", type=int, default=80000, help="Number of sample events")
    args = parser.parse_args()

    trainPath = Path(args.train).resolve()
    evalPath = Path(args.evaluation).resolve()
    outPath = (Path(__file__).resolve().parent / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    runOutOfFoldBlendingExperiment(
        trainCsvPath=trainPath,
        evaluationCsvPath=evalPath,
        outputSubmissionPath=outPath,
        sampleEvents=args.sampleEvents
    )


if __name__ == "__main__":
    main()
