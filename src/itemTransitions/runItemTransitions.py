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
class ItemTransitionConfig:
    """
    Configuration parameters for sequential item-to-item transition features,
    co-click similarities, and choice-aware ensemble ranking.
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
    transitionSmoothingAlpha: float = 20.0
    learningRate: float = 0.08
    maxIter: int = 85
    minSamplesLeaf: int = 25
    blendWeightGbdt: float = 0.92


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
    config: ItemTransitionConfig,
    numSampleEvents: int = 80000
) -> Tuple[EventContainer, EventContainer]:
    """
    Loads training events using Polars and creates a chronological split
    holding out the first event per user in the final 24-hour window.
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
    evalContainer: Optional[EventContainer],
    totalUsers: int,
    totalItems: int,
    config: ItemTransitionConfig
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Builds exposure-corrected positive clicks and impression sparse matrices.
    Incorporates prior history clicks for rich user representation.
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

    allContainers = [fitContainer] + ([evalContainer] if evalContainer is not None else [])
    for container in allContainers:
        for evIdx in range(container.numEvents):
            uIdx = int(container.userIndices[evIdx])
            hLen = int(container.historyLengths[evIdx])
            evHist = container.historyItems[evIdx]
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
    config: ItemTransitionConfig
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
    config: ItemTransitionConfig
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


class ItemTransitionMiner:
    """
    Mines directed sequential transitions and symmetric co-click patterns
    from user interaction histories to model sequential affinity.
    """
    def __init__(self, totalItems: int, alpha: float = 20.0):
        self.totalItems = totalItems
        self.alpha = alpha
        self.transitionGraph: Dict[int, Dict[int, float]] = {}
        self.itemOutCounts: Dict[int, float] = {}
        self.itemInCounts: Dict[int, float] = {}
        self.coClickGraph: Dict[int, Dict[int, float]] = {}
        self.itemPop: Dict[int, float] = {}
        self.totalTransitions: float = 0.0

    def fit(self, fitContainer: EventContainer) -> None:
        """
        Builds directed transition and co-click matrices from histories and training clicks.
        """
        startTime = time.time()
        print("Mining sequential item transitions and co-click similarity graph...")

        for evIdx in range(fitContainer.numEvents):
            hLen = int(fitContainer.historyLengths[evIdx])
            if hLen == 0:
                continue

            hist = fitContainer.historyItems[evIdx, :hLen]
            # Consecutive historical transitions
            for step in range(hLen - 1):
                srcItem = int(hist[step])
                dstItem = int(hist[step + 1])
                if srcItem >= 0 and dstItem >= 0:
                    if srcItem not in self.transitionGraph:
                        self.transitionGraph[srcItem] = {}
                    self.transitionGraph[srcItem][dstItem] = self.transitionGraph[srcItem].get(dstItem, 0.0) + 1.0
                    self.itemOutCounts[srcItem] = self.itemOutCounts.get(srcItem, 0.0) + 1.0
                    self.itemInCounts[dstItem] = self.itemInCounts.get(dstItem, 0.0) + 1.0
                    self.totalTransitions += 1.0

            # Last history item to clicked candidate transition
            clickPositions = np.where(fitContainer.clickedLabels[evIdx] == 1)[0]
            if len(clickPositions) > 0:
                clickedItem = int(fitContainer.candidateIndices[evIdx, clickPositions[0]])
                lastHistItem = int(hist[-1])
                if lastHistItem >= 0 and clickedItem >= 0:
                    if lastHistItem not in self.transitionGraph:
                        self.transitionGraph[lastHistItem] = {}
                    self.transitionGraph[lastHistItem][clickedItem] = self.transitionGraph[lastHistItem].get(clickedItem, 0.0) + 1.0
                    self.itemOutCounts[lastHistItem] = self.itemOutCounts.get(lastHistItem, 0.0) + 1.0
                    self.itemInCounts[clickedItem] = self.itemInCounts.get(clickedItem, 0.0) + 1.0
                    self.totalTransitions += 1.0

            # Co-clicks in session history
            uniqueHistoryItems = set(int(it) for it in hist if it >= 0)
            if len(clickPositions) > 0:
                uniqueHistoryItems.add(int(fitContainer.candidateIndices[evIdx, clickPositions[0]]))

            historyList = list(uniqueHistoryItems)
            for it in historyList:
                self.itemPop[it] = self.itemPop.get(it, 0.0) + 1.0

            for iPos in range(len(historyList)):
                itemA = historyList[iPos]
                for jPos in range(iPos + 1, len(historyList)):
                    itemB = historyList[jPos]
                    if itemA not in self.coClickGraph:
                        self.coClickGraph[itemA] = {}
                    if itemB not in self.coClickGraph:
                        self.coClickGraph[itemB] = {}
                    self.coClickGraph[itemA][itemB] = self.coClickGraph[itemA].get(itemB, 0.0) + 1.0
                    self.coClickGraph[itemB][itemA] = self.coClickGraph[itemB].get(itemA, 0.0) + 1.0

        elapsed = time.time() - startTime
        print(f"Mined {int(self.totalTransitions):,} transitions across {len(self.transitionGraph):,} source items in {elapsed:.2f}s.")

    def getSmoothedTransition(self, srcItem: int, dstItem: int) -> float:
        """
        Calculates Dirichlet-smoothed transition probability P(dstItem | srcItem).
        """
        globalPrior = (self.itemInCounts.get(dstItem, 0.0) + 1.0) / (self.totalTransitions + float(self.totalItems))
        if srcItem not in self.transitionGraph:
            return globalPrior

        srcTransitions = self.transitionGraph[srcItem]
        rawCount = srcTransitions.get(dstItem, 0.0)
        outCount = self.itemOutCounts.get(srcItem, 0.0)
        return (rawCount + self.alpha * globalPrior) / (outCount + self.alpha)

    def getCoClickSimilarity(self, itemA: int, itemB: int) -> float:
        """
        Calculates cosine-normalized co-click similarity.
        """
        if itemA not in self.coClickGraph:
            return 0.0
        coCount = self.coClickGraph[itemA].get(itemB, 0.0)
        if coCount == 0.0:
            return 0.0
        popA = self.itemPop.get(itemA, 1.0)
        popB = self.itemPop.get(itemB, 1.0)
        return coCount / math.sqrt(popA * popB)

    def computeAffinityWindows(
        self,
        candidateItem: int,
        historyItems: List[int],
        windowSizes: List[int]
    ) -> List[float]:
        """
        Computes candidate affinity to the user's last 1, 3, 5, and 20 clicked items.
        Returns pairs of [smoothedTransition, coClickSimilarity] for each window size.
        """
        results: List[float] = []
        if not historyItems:
            return [0.0] * (len(windowSizes) * 2)

        for windowSize in windowSizes:
            subHistory = historyItems[-windowSize:]
            transTotal = 0.0
            coTotal = 0.0
            weightSum = 0.0

            subLen = len(subHistory)
            for idx, histItem in enumerate(subHistory):
                # Recency ramp giving highest weight to the most recent items
                recencyWeight = math.exp(-0.35 * (subLen - 1 - idx))
                transScore = self.getSmoothedTransition(histItem, candidateItem)
                coScore = self.getCoClickSimilarity(histItem, candidateItem)

                transTotal += recencyWeight * transScore
                coTotal += recencyWeight * coScore
                weightSum += recencyWeight

            results.append(transTotal / weightSum if weightSum > 0 else 0.0)
            results.append(coTotal / weightSum if weightSum > 0 else 0.0)

        return results


def extractFeatureMatrix(
    container: EventContainer,
    latentModel: LatentModel,
    cosineScores: np.ndarray,
    transitionMiner: Optional[ItemTransitionMiner],
    config: ItemTransitionConfig
) -> np.ndarray:
    """
    Constructs feature matrix:
      - 17 Choice-Aware features (SVD cosine, softmax, differentials, rank, repeat, degree priors)
      - 8 Item-to-item sequential transition features (affinity to last 1, 3, 5, 20 clicked items)
    """
    numEvents = container.numEvents
    totalRows = numEvents * config.rowsPerEvent
    includeTransitions = transitionMiner is not None
    extraDim = 8 if includeTransitions else 0
    totalDim = 8 + config.numComponents + extraDim

    features = np.empty((totalRows, totalDim), dtype=np.float32)
    tau = config.choiceTemperature
    itemDeg = latentModel.itemDegrees
    windowSizes = [1, 3, 5, 20]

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

            if includeTransitions:
                transitionFeatures = transitionMiner.computeAffinityWindows(iIdx, histList, windowSizes)
                features[rowIdx, 8 + config.numComponents:totalDim] = transitionFeatures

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


def runItemTransitionsExperiment(
    trainCsvPath: Path,
    evaluationCsvPath: Path,
    outputSubmissionPath: Path,
    sampleEvents: int = 80000
) -> None:
    """
    Executes Item-to-item transition features experiment.
    Evaluates candidate affinity to user's last 1, 3, 5, and 20 clicked items.
    """
    config = ItemTransitionConfig()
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
    print("STEP 1: Fitting Latent SVD and Mining Sequential Transitions")
    print("=======================================================")

    posMatrix, impMatrix = buildInteractionMatrices(
        fitContainer,
        evalContainer=None,
        totalUsers=encoder.numUsers,
        totalItems=encoder.numItems,
        config=config
    )
    latentModel = fitLatentModel(posMatrix, impMatrix, config)

    transitionMiner = ItemTransitionMiner(totalItems=encoder.numItems, alpha=config.transitionSmoothingAlpha)
    transitionMiner.fit(fitContainer)

    fitCosine = computeCandidateCosineScores(latentModel, fitContainer, config)
    valCosine = computeCandidateCosineScores(latentModel, valContainer, config)

    stageOneAuc = float(roc_auc_score(valLabels, valCosine.ravel()))
    print(f"Stage 1 Exposure-Corrected SVD Validation ROC AUC: {stageOneAuc:.5f}")

    print("\n=======================================================")
    print("STEP 2: Evaluating Lift from Item-to-Item Transition Features")
    print("=======================================================")

    # Baseline: SVD + Choice Features (without transition features)
    print("Training Baseline GBDT (without transition features)...")
    xFitBaseline = extractFeatureMatrix(fitContainer, latentModel, fitCosine, None, config)
    xValBaseline = extractFeatureMatrix(valContainer, latentModel, valCosine, None, config)
    yFit = fitContainer.clickedLabels.ravel()
    yVal = valContainer.clickedLabels.ravel()

    baselineClassifier = HistGradientBoostingClassifier(
        max_iter=config.maxIter,
        learning_rate=config.learningRate,
        min_samples_leaf=config.minSamplesLeaf,
        random_state=42
    )
    baselineClassifier.fit(xFitBaseline, yFit)
    valProbsBaseline = baselineClassifier.predict_proba(xValBaseline)[:, 1]
    normValCosine = (valCosine.ravel() * 0.5) + 0.5
    hybridBaselineProbs = (config.blendWeightGbdt * valProbsBaseline) + ((1.0 - config.blendWeightGbdt) * normValCosine)
    baselineAuc = float(roc_auc_score(yVal, hybridBaselineProbs))
    print(f"Baseline GBDT Validation ROC AUC: {baselineAuc:.5f}")

    # Proposed: SVD + Choice + Item Transition Features (last 1, 3, 5, 20 clicks)
    print("Training Proposed GBDT (with sequential transition features: last 1, 3, 5, 20 clicks)...")
    xFitProposed = extractFeatureMatrix(fitContainer, latentModel, fitCosine, transitionMiner, config)
    xValProposed = extractFeatureMatrix(valContainer, latentModel, valCosine, transitionMiner, config)

    proposedClassifier = HistGradientBoostingClassifier(
        max_iter=config.maxIter,
        learning_rate=config.learningRate,
        min_samples_leaf=config.minSamplesLeaf,
        random_state=42
    )
    proposedClassifier.fit(xFitProposed, yFit)
    valProbsProposed = proposedClassifier.predict_proba(xValProposed)[:, 1]
    hybridProposedProbs = (config.blendWeightGbdt * valProbsProposed) + ((1.0 - config.blendWeightGbdt) * normValCosine)
    proposedAuc = float(roc_auc_score(yVal, hybridProposedProbs))

    lift = proposedAuc - baselineAuc
    print(f"Proposed GBDT Validation ROC AUC: {proposedAuc:.5f}")
    print(f"Lift from Item-to-Item Transitions: {lift:+.5f} ({'+' if lift >= 0 else ''}{lift * 100:.3f}% AUC points)")

    defaultAccuracy = float(accuracy_score(yVal, (hybridProposedProbs >= 0.50).astype(int)))
    fpr, tpr, thresh = roc_curve(yVal, hybridProposedProbs)
    bestThresh = float(thresh[np.argmax(tpr - fpr)])
    optimalAccuracy = float(accuracy_score(yVal, (hybridProposedProbs >= bestThresh).astype(int)))

    # Slate-level Top-K recommendation accuracy
    valPreds2d = hybridProposedProbs.reshape(valContainer.numEvents, config.rowsPerEvent)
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

    evalCosine = computeCandidateCosineScores(latentModel, evalContainer, config)
    xEval = extractFeatureMatrix(evalContainer, latentModel, evalCosine, transitionMiner, config)
    evalProbsGbdt = proposedClassifier.predict_proba(xEval)[:, 1]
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
    parser = argparse.ArgumentParser(description="Item-to-Item Transition Features")
    parser.add_argument("--train", default=str(projectRoot / "data" / "train.csv"), help="Path to train.csv")
    parser.add_argument("--evaluation", default=str(projectRoot / "data" / "evaluation.csv"), help="Path to evaluation.csv")
    parser.add_argument("--out", default="itemTransitionsSubmission.csv", help="Output submission CSV path")
    parser.add_argument("--sampleEvents", type=int, default=80000, help="Number of sample events")
    args = parser.parse_args()

    trainPath = Path(args.train).resolve()
    evalPath = Path(args.evaluation).resolve()
    outPath = (Path(__file__).resolve().parent / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    runItemTransitionsExperiment(
        trainCsvPath=trainPath,
        evaluationCsvPath=evalPath,
        outputSubmissionPath=outPath,
        sampleEvents=args.sampleEvents
    )


if __name__ == "__main__":
    main()
