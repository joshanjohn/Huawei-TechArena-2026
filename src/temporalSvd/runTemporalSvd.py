import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve


@dataclass
class TemporalSvdConfig:
    """
    Configuration parameters for temporal SVD comparison,
    leakage-safe validation, and choice-aware GBDT ranking.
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
    learningRate: float = 0.08
    maxIter: int = 80
    minSamplesLeaf: int = 25
    blendWeightGbdt: float = 0.92
    recentWindowHours: float = 48.0
    decayHalfLifeHours: float = 36.0


@dataclass
class EventContainer:
    """
    Contiguous array structures storing 10-candidate slates and click histories.
    """
    numEvents: int
    userIndices: np.ndarray
    candidateIndices: np.ndarray
    timestamps: np.ndarray
    clickedLabels: np.ndarray
    rowIds: np.ndarray
    historyItems: np.ndarray
    historyLengths: np.ndarray


@dataclass
class LatentFactorModel:
    """
    Orthogonal latent representations for users and items.
    """
    userDirect: np.ndarray
    userFolded: np.ndarray
    itemVectors: np.ndarray
    itemDegrees: np.ndarray


class CategoricalIdEncoder:
    """
    Encodes string user and item identifiers into contiguous indices.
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
    config: TemporalSvdConfig,
    numSampleEvents: int = 80000
) -> Tuple[EventContainer, EventContainer]:
    """
    Loads training events using Polars lazy execution and splits chronologically
    into a fitting set and a held-out chronological validation set.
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

    # Sort strictly chronologically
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
    print(f"Chronological split completed in {elapsed:.2f}s.")
    print(f"Fit window: {fitContainer.numEvents:,} events, Val window: {valContainer.numEvents:,} events.")
    return fitContainer, valContainer


def buildTemporalInteractionMatrices(
    fitContainer: EventContainer,
    totalUsers: int,
    totalItems: int,
    config: TemporalSvdConfig,
    temporalMode: str = "current",
    cutoffTimestamp: Optional[int] = None
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Constructs exposure-corrected positive clicks and impression matrices.
    Supports 3 temporal schemes:
      - 'current': all interactions up to cutoff weighted equally
      - 'recent': interactions restricted to recent window
      - 'decayed': interactions discounted by exponential time decay
    """
    referenceCutoff = cutoffTimestamp if cutoffTimestamp is not None else int(np.max(fitContainer.timestamps))
    windowSeconds = config.recentWindowHours * 3600.0
    decayLambda = math.log(2.0) / (config.decayHalfLifeHours * 3600.0)

    pairClicks: Dict[Tuple[int, int], float] = {}
    pairImpressions: Dict[Tuple[int, int], float] = {}

    # Event clicks and impressions
    for evIdx in range(fitContainer.numEvents):
        uIdx = int(fitContainer.userIndices[evIdx])
        evTime = int(fitContainer.timestamps[evIdx])

        if temporalMode == "recent" and (referenceCutoff - evTime > windowSeconds):
            continue

        timeWeight = 1.0
        if temporalMode == "decayed":
            elapsed = max(referenceCutoff - evTime, 0)
            timeWeight = math.exp(-decayLambda * elapsed)

        candItems = fitContainer.candidateIndices[evIdx]
        evClicks = fitContainer.clickedLabels[evIdx]

        for pos in range(config.rowsPerEvent):
            iIdx = int(candItems[pos])
            key = (uIdx, iIdx)

            curImp = pairImpressions.get(key, 0.0)
            if curImp < config.impressionCap:
                pairImpressions[key] = curImp + timeWeight

            if evClicks[pos] == 1:
                pairClicks[key] = pairClicks.get(key, 0.0) + timeWeight

    # User history clicks (warm-up & prior session clicks)
    for evIdx in range(fitContainer.numEvents):
        uIdx = int(fitContainer.userIndices[evIdx])
        hLen = int(fitContainer.historyLengths[evIdx])
        evHist = fitContainer.historyItems[evIdx]
        for hPos in range(hLen):
            iIdx = int(evHist[hPos])
            if iIdx >= 0:
                key = (uIdx, iIdx)
                pairClicks[key] = pairClicks.get(key, 0.0) + 1.0

    posRows = np.fromiter((k[0] for k in pairClicks.keys()), dtype=np.int32, count=len(pairClicks))
    posCols = np.fromiter((k[1] for k in pairClicks.keys()), dtype=np.int32, count=len(pairClicks))
    posCounts = np.fromiter(pairClicks.values(), dtype=np.float32, count=len(pairClicks))
    posVals = 1.0 + config.repeatDamping * np.log(np.maximum(posCounts, 1e-4))

    impRows = np.fromiter((k[0] for k in pairImpressions.keys()), dtype=np.int32, count=len(pairImpressions))
    impCols = np.fromiter((k[1] for k in pairImpressions.keys()), dtype=np.int32, count=len(pairImpressions))
    impVals = np.fromiter(pairImpressions.values(), dtype=np.float32, count=len(pairImpressions))

    matrixShape = (totalUsers, totalItems)
    posMatrix = sparse.csr_matrix((posVals, (posRows, posCols)), shape=matrixShape, dtype=np.float32)
    impMatrix = sparse.csr_matrix((impVals, (impRows, impCols)), shape=matrixShape, dtype=np.float32)
    return posMatrix, impMatrix


def fitLatentFactorModel(
    posMatrix: sparse.csr_matrix,
    impMatrix: sparse.csr_matrix,
    config: TemporalSvdConfig
) -> LatentFactorModel:
    """
    Fits Exposure-Corrected Truncated SVD and returns unit-normalized latent vectors.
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

    return LatentFactorModel(
        userDirect=userDirect.astype(np.float32),
        userFolded=userFolded.astype(np.float32),
        itemVectors=itemEmbeddings.astype(np.float32),
        itemDegrees=itemDeg.astype(np.float32)
    )


def computeCandidateCosineScores(
    model: LatentFactorModel,
    container: EventContainer,
    config: TemporalSvdConfig
) -> np.ndarray:
    """
    Computes unit-normalized blended cosine similarity scores for all candidate slates.
    """
    uDir = model.userDirect[container.userIndices]
    uFold = model.userFolded[container.userIndices]
    uBlended = (1.0 - config.foldBlend) * uDir + config.foldBlend * uFold
    uNorms = np.linalg.norm(uBlended, axis=1, keepdims=True)
    uNorms[uNorms == 0] = 1.0
    uBlended = uBlended / uNorms

    candVecs = model.itemVectors[container.candidateIndices]
    scores = np.einsum("nk,nck->nc", uBlended, candVecs)
    return scores.astype(np.float32)


def extractChoiceFeatureMatrix(
    container: EventContainer,
    model: LatentFactorModel,
    cosineScores: np.ndarray,
    config: TemporalSvdConfig
) -> np.ndarray:
    """
    Extracts 17 choice-aware competitive signals:
      - raw cosine similarity
      - multinomial choice softmax (tau=0.15)
      - score margin to event mean
      - score margin to event max
      - intra-slate rank order (1 to 10)
      - candidate repeat indicator
      - positional history recency score
      - log item popularity prior
      - 9 latent coordinate cross-products
    """
    numEvents = container.numEvents
    totalRows = numEvents * config.rowsPerEvent
    featureDim = 8 + config.numComponents

    features = np.empty((totalRows, featureDim), dtype=np.float32)
    tau = config.choiceTemperature
    itemDeg = model.itemDegrees

    for evIdx in range(numEvents):
        uIdx = int(container.userIndices[evIdx])
        uDir = model.userDirect[uIdx]
        uFold = model.userFolded[uIdx]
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
        candVecs = model.itemVectors[candItems]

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


def runTemporalSvdExperiment(
    trainCsvPath: Path,
    evaluationCsvPath: Path,
    outputSubmissionPath: Path,
    sampleEvents: int = 80000
) -> None:
    """
    Executes the Temporal SVD and leakage-safe validation experiment.
    """
    config = TemporalSvdConfig()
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
    cutoffTime = int(fitContainer.timestamps.max())

    print("\n=======================================================")
    print("STEP 1: Chronological Validation Comparison Across SVD Modes")
    print("=======================================================")

    modes = ["current", "recent", "decayed"]
    modeResults: Dict[str, Tuple[float, LatentFactorModel]] = {}

    for mode in modes:
        modeStartTime = time.time()
        print(f"\nEvaluating Temporal Factorization Mode: '{mode}'...")
        posMatrix, impMatrix = buildTemporalInteractionMatrices(
            fitContainer,
            totalUsers=encoder.numUsers,
            totalItems=encoder.numItems,
            config=config,
            temporalMode=mode,
            cutoffTimestamp=cutoffTime
        )

        latentModel = fitLatentFactorModel(posMatrix, impMatrix, config)
        valCosine = computeCandidateCosineScores(latentModel, valContainer, config)
        stageOneAuc = float(roc_auc_score(valLabels, valCosine.ravel()))
        modeElapsed = time.time() - modeStartTime
        print(f"Mode '{mode}' Stage 1 Validation ROC AUC: {stageOneAuc:.5f} (in {modeElapsed:.1f}s)")
        modeResults[mode] = (stageOneAuc, latentModel)

    bestMode = max(modeResults.keys(), key=lambda k: modeResults[k][0])
    bestStageOneAuc, bestLatentModel = modeResults[bestMode]
    baselineAuc = modeResults["current"][0]
    lift = bestStageOneAuc - baselineAuc
    print(f"\nWinning Temporal SVD Mode: '{bestMode}' (Stage 1 ROC AUC: {bestStageOneAuc:.5f}, Lift: {lift:+.5f})")

    print("\n=======================================================")
    print("STEP 2: Training Choice-Aware GBDT on Winning SVD Model")
    print("=======================================================")

    fitCosine = computeCandidateCosineScores(bestLatentModel, fitContainer, config)
    valCosine = computeCandidateCosineScores(bestLatentModel, valContainer, config)

    xFit = extractChoiceFeatureMatrix(fitContainer, bestLatentModel, fitCosine, config)
    yFit = fitContainer.clickedLabels.ravel()

    xVal = extractChoiceFeatureMatrix(valContainer, bestLatentModel, valCosine, config)
    yVal = valContainer.clickedLabels.ravel()

    classifier = HistGradientBoostingClassifier(
        max_iter=config.maxIter,
        learning_rate=config.learningRate,
        min_samples_leaf=config.minSamplesLeaf,
        random_state=42
    )
    classifier.fit(xFit, yFit)

    gbdtValProbs = classifier.predict_proba(xVal)[:, 1]
    normValCosine = (valCosine.ravel() * 0.5) + 0.5
    hybridValProbs = (config.blendWeightGbdt * gbdtValProbs) + ((1.0 - config.blendWeightGbdt) * normValCosine)

    finalValAuc = float(roc_auc_score(yVal, hybridValProbs))
    defaultAccuracy = float(accuracy_score(yVal, (hybridValProbs >= 0.50).astype(int)))
    fpr, tpr, thresh = roc_curve(yVal, hybridValProbs)
    bestThresh = float(thresh[np.argmax(tpr - fpr)])
    optimalAccuracy = float(accuracy_score(yVal, (hybridValProbs >= bestThresh).astype(int)))

    # Slate-level Top-K accuracy
    valPreds2d = hybridValProbs.reshape(valContainer.numEvents, config.rowsPerEvent)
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

    print(f"Stage 2 Hybrid Validation ROC AUC: {finalValAuc:.5f}")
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

    evalCosine = computeCandidateCosineScores(bestLatentModel, evalContainer, config)
    xEval = extractChoiceFeatureMatrix(evalContainer, bestLatentModel, evalCosine, config)
    evalProbsGbdt = classifier.predict_proba(xEval)[:, 1]
    normEvalCosine = (evalCosine.ravel() * 0.5) + 0.5
    finalEvalProbs = (config.blendWeightGbdt * evalProbsGbdt) + ((1.0 - config.blendWeightGbdt) * normEvalCosine)
    finalEvalProbs = np.clip(finalEvalProbs, 0.000001, 0.999999)

    outputSubmissionPath.parent.mkdir(parents=True, exist_ok=True)
    flatRowIds = evalContainer.rowIds.ravel()
    with open(outputSubmissionPath, "w", newline="", encoding="utf-8") as outHandle:
        writer = csv.writer(outHandle)
        writer.writerow(["rowid", "predicted_probability"])
        for rId, prob in zip(flatRowIds, finalEvalProbs):
            writer.writerow([rId, f"{prob:.6f}"])

    print(f"Submission written to: {outputSubmissionPath}")
    auditSubmissionFile(outputSubmissionPath, evaluationCsvPath)


def main():
    projectRoot = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Temporal SVD and Leakage-Safe Validation")
    parser.add_argument("--train", default=str(projectRoot / "data" / "train.csv"), help="Path to train.csv")
    parser.add_argument("--evaluation", default=str(projectRoot / "data" / "evaluation.csv"), help="Path to evaluation.csv")
    parser.add_argument("--out", default="temporalSvdSubmission.csv", help="Output submission CSV path")
    parser.add_argument("--sampleEvents", type=int, default=80000, help="Number of sample events")
    args = parser.parse_args()

    trainPath = Path(args.train).resolve()
    evalPath = Path(args.evaluation).resolve()
    outPath = (Path(__file__).resolve().parent / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    runTemporalSvdExperiment(
        trainCsvPath=trainPath,
        evaluationCsvPath=evalPath,
        outputSubmissionPath=outPath,
        sampleEvents=args.sampleEvents
    )


if __name__ == "__main__":
    main()
