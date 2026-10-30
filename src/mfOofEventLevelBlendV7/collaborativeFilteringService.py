"""
MPS-Accelerated Collaborative Filtering, Choice-Likelihood Refinement, Full-Likelihood Softmax MF,
and 5-Way Bipartite Graph Propagation Service for mfOofEventLevelBlendV2.
Strictly adheres to zero-underscore naming convention.
"""

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.sparse.linalg import svds
import torch
import torch.nn.functional as F

from commonConfig import ExecutionTimer, defaultSeed, secondsPerDay, trainStartTimestamp
from pointInTimeFeaturesV7 import appendSlateRelativeFeatures, buildClickLog
from validationService import ValidationSplit

executionDevice = "mps" if torch.backends.mps.is_available() else "cpu"

svdVariants = [
    ("svd96", "sym", 96, None),
    ("rsvd16", "sym", 16, 1.0),
    ("t01k16", "sym", 16, 0.1),
    ("g16", "glob", 16, 2),
    ("g20", "glob", 20, 2),
    ("g28", "glob", 28, 2),
]


def computeTruncatedSvd(sparseMatrix: sp.spmatrix, rankK: int):
    """Computes top-k singular triplets sorted in descending order of singular values."""
    leftVecs, singVals, rightVecsT = svds(sparseMatrix, k=rankK, random_state=0)
    order = np.argsort(-singVals)
    return leftVecs[:, order], singVals[order], rightVecsT[order]


def fitPointInTimeItemFactors(clicksFrame: pl.DataFrame, numUsers: int, numItems: int) -> dict:
    """Fits symmetric and global-component SVD item factors on clicks strictly before cutoff."""
    uniquePairs = clicksFrame.select("user", "item").unique()
    clickMatrix = sp.csr_matrix(
        (np.ones(uniquePairs.height), (uniquePairs["user"].to_numpy(), uniquePairs["item"].to_numpy())),
        shape=(numUsers, numItems),
    )
    userDegrees = np.asarray(clickMatrix.sum(axis=1)).ravel()
    itemDegrees = np.asarray(clickMatrix.sum(axis=0)).ravel()

    factorsOutput = {}
    svdCache = {}

    for variantName, variantKind, rankK, regParam in svdVariants:
        if variantKind == "sym":
            tauUser, tauItem = (
                (0.0, 0.0)
                if regParam is None
                else (regParam * userDegrees.mean(), regParam * itemDegrees.mean())
            )
            cacheKey = ("sym", regParam)
            maxK = max(
                kk for _, kd, kk, pp in svdVariants if kd == "sym" and pp == regParam
            )
            itemWeights = (itemDegrees > 0) / np.sqrt(np.maximum(itemDegrees + tauItem, 1e-9))
            if cacheKey not in svdCache:
                normMatrix = (
                    sp.diags(1.0 / np.sqrt(np.maximum(userDegrees + tauUser, 1e-9)))
                    @ clickMatrix
                    @ sp.diags(itemWeights)
                )
                svdCache[cacheKey] = computeTruncatedSvd(normMatrix, maxK)
            _, _, rightVecsT = svdCache[cacheKey]
            factorsOutput[variantName] = (
                rightVecsT[:rankK].T.astype(np.float32),
                itemWeights.astype(np.float32),
                tauUser,
            )
        else:
            cacheKey = ("glob", regParam)
            keepUsers = userDegrees >= regParam
            keepItems = itemDegrees >= regParam
            filteredMatrix = (
                sp.diags(keepUsers.astype(float))
                @ clickMatrix
                @ sp.diags(keepItems.astype(float))
            )
            filtUserDeg = np.asarray(filteredMatrix.sum(axis=1)).ravel()
            filtItemDeg = np.asarray(filteredMatrix.sum(axis=0)).ravel()
            itemWeights = keepItems / np.sqrt(np.maximum(filtItemDeg, 1.0))
            if cacheKey not in svdCache:
                normMatrix = (
                    sp.diags(1.0 / np.sqrt(np.maximum(filtUserDeg, 1.0)))
                    @ filteredMatrix
                    @ sp.diags(itemWeights)
                )
                svdCache[cacheKey] = computeTruncatedSvd(normMatrix, 100)
            leftVecs, _, rightVecsT = svdCache[cacheKey]
            globalComponents = np.where((np.abs(leftVecs) > 1e-3).mean(axis=0) > 0.2)[0][1 : rankK + 1]
            factorsOutput[variantName] = (
                rightVecsT[globalComponents].T.astype(np.float32),
                itemWeights.astype(np.float32),
                0.0,
            )

    return factorsOutput


def buildUserPointInTimeClickMatrix(
    queryEvents: pl.DataFrame,
    clickLogFrame: pl.DataFrame,
    numItems: int,
) -> sp.csr_matrix:
    """Constructs a sparse matrix of each query event's distinct clicked items strictly before event timestamp."""
    indexedQueries = queryEvents.select("event_idx", "user", "ts").with_columns(
        pl.int_range(pl.len()).alias("rowPos")
    )
    joinedClicks = (
        indexedQueries.join(
            clickLogFrame.select("user", "item", pl.col("ts").alias("clickTs")),
            on="user",
        )
        .filter(pl.col("clickTs") < pl.col("ts"))
        .select("rowPos", "item")
        .unique()
    )
    return sp.csr_matrix(
        (
            np.ones(joinedClicks.height, dtype=np.float32),
            (joinedClicks["rowPos"].to_numpy(), joinedClicks["item"].to_numpy()),
        ),
        shape=(indexedQueries.height, numItems),
    )


def scoreSvdFoldInEvents(
    queryEvents: pl.DataFrame,
    candidateItems: np.ndarray,
    clickLogFrame: pl.DataFrame,
    factorsDict: dict,
    numItems: int,
) -> dict:
    """Computes point-in-time user fold-in SVD dot products for all candidate items."""
    userClickMat = buildUserPointInTimeClickMatrix(queryEvents, clickLogFrame, numItems)
    userDegrees = np.asarray(userClickMat.sum(axis=1)).ravel()
    scoresDict = {}
    for variantName, (itemVecs, itemWeights, tauUser) in factorsDict.items():
        weightedClicks = (
            sp.diags(1.0 / np.sqrt(np.maximum(userDegrees + tauUser, 1e-9)))
            @ userClickMat
            @ sp.diags(itemWeights)
        )
        foldedUserVecs = np.asarray(weightedClicks @ itemVecs)
        scoresDict[variantName] = np.einsum("nd,nkd->nk", foldedUserVecs, itemVecs[candidateItems])
    scoresDict["nClicksKnown"] = np.repeat(userDegrees[:, None], 10, axis=1)
    return scoresDict


def computeRepeatPositionFeatures(candidateItems: np.ndarray, historyMatrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes repeat count (0..5) and 1-based position from end of last occurrence (0 if absent)."""
    historyWidth = historyMatrix.shape[1]
    matches = candidateItems[:, :, None] == historyMatrix[:, None, :]
    repeatCount = np.minimum(matches.sum(axis=-1), 5).astype(np.int64)
    lastIdx = historyWidth - 1 - np.argmax(matches[:, :, ::-1], axis=-1)
    repeatPos = np.where(matches.any(axis=-1), historyWidth - lastIdx, 0).astype(np.int64)
    return repeatCount, repeatPos


def refineChoiceFactorsMps(
    arraysBundle: dict,
    trainEventRows: np.ndarray,
    initialUsers: np.ndarray,
    initialItems: np.ndarray,
    lambdaReg: float = 1.0,
    lambdaBias: float = 1.0,
    learningRate: float = 0.01,
    numEpochs: int = 3,
    batchSize: int = 4096,
    seedValue: int = defaultSeed,
) -> dict:
    """MPS-accelerated 11-way choice-likelihood refinement of SVD factors anchored to (U0, V0)."""
    torch.manual_seed(seedValue)
    numUsers, numItems = initialUsers.shape[0], initialItems.shape[0]
    scaleU = 1.0 / (np.abs(initialUsers[np.abs(initialUsers).sum(axis=1) > 0]).mean() + 1e-9) / 4.0
    scaleV = 1.0 / (np.abs(initialItems[np.abs(initialItems).sum(axis=1) > 0]).mean() + 1e-9) / 4.0

    anchorU = torch.tensor(initialUsers * scaleU, dtype=torch.float32, device=executionDevice)
    anchorV = torch.tensor(initialItems * scaleV, dtype=torch.float32, device=executionDevice)

    repCnt, repPos = computeRepeatPositionFeatures(
        arraysBundle["items"][trainEventRows],
        arraysBundle["hist"][trainEventRows],
    )
    clickMat = arraysBundle["clicked"][trainEventRows]

    trainU = torch.tensor(arraysBundle["user"][trainEventRows], dtype=torch.long, device=executionDevice)
    trainIt = torch.tensor(arraysBundle["items"][trainEventRows], dtype=torch.long, device=executionDevice)
    trainCnt = torch.tensor(repCnt, dtype=torch.long, device=executionDevice)
    trainPos = torch.tensor(repPos, dtype=torch.long, device=executionDevice)
    trainY = torch.tensor(
        np.where(clickMat.max(axis=1) == 1, clickMat.argmax(axis=1) + 1, 0),
        dtype=torch.long,
        device=executionDevice,
    )

    paramU = torch.nn.Parameter(anchorU.clone())
    paramV = torch.nn.Parameter(anchorV.clone())
    paramBi = torch.nn.Parameter(torch.zeros(numItems, device=executionDevice))
    paramAu = torch.nn.Parameter(torch.zeros(numUsers, device=executionDevice))
    paramAlpha = torch.nn.Parameter(torch.tensor(1.0, device=executionDevice))
    paramRc = torch.nn.Parameter(torch.zeros(6, device=executionDevice))
    paramRp = torch.nn.Parameter(torch.zeros(21, device=executionDevice))
    paramC0 = torch.nn.Parameter(torch.tensor(0.0, device=executionDevice))

    paramsDict = {
        "U": paramU,
        "V": paramV,
        "bi": paramBi,
        "au": paramAu,
        "alpha": paramAlpha,
        "rc": paramRc,
        "rp": paramRp,
        "c0": paramC0,
    }
    optimizer = torch.optim.Adam(paramsDict.values(), lr=learningRate)
    numTrain = len(trainEventRows)

    for _ in range(numEpochs):
        perm = torch.randperm(numTrain, device=executionDevice)
        for startIdx in range(0, numTrain, batchSize):
            batchIdx = perm[startIdx : startIdx + batchSize]
            uBatch = trainU[batchIdx]
            itBatch = trainIt[batchIdx]
            cBatch = trainCnt[batchIdx]
            pBatch = trainPos[batchIdx]

            candScores = (
                paramAlpha * (paramU[uBatch][:, None, :] * paramV[itBatch]).sum(dim=-1)
                + paramBi[itBatch]
                + paramRc[cBatch]
                + paramRp[pBatch]
            )
            logits = torch.cat([(paramAu[uBatch] + paramC0)[:, None], candScores], dim=1)
            loss = F.cross_entropy(logits, trainY[batchIdx])

            uniqU = uBatch.unique()
            uniqI = itBatch.reshape(-1).unique()
            regPenalty = (
                lambdaReg * ((paramU[uniqU] - anchorU[uniqU]) ** 2).sum()
                + lambdaReg * ((paramV[uniqI] - anchorV[uniqI]) ** 2).sum()
                + lambdaBias * ((paramBi[uniqI] ** 2).sum() + (paramAu[uniqU] ** 2).sum())
            ) / len(batchIdx)

            optimizer.zero_grad()
            (loss + regPenalty).backward()
            optimizer.step()

    return {k: v.detach().cpu() for k, v in paramsDict.items()}


def scoreRefinedChoiceFactors(paramsDict: dict, arraysBundle: dict, targetRows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores events using the refined choice-likelihood SVD model."""
    repCnt, repPos = computeRepeatPositionFeatures(
        arraysBundle["items"][targetRows],
        arraysBundle["hist"][targetRows],
    )
    with torch.no_grad():
        uTensor = torch.tensor(arraysBundle["user"][targetRows], dtype=torch.long)
        itTensor = torch.tensor(arraysBundle["items"][targetRows], dtype=torch.long)
        cTensor = torch.tensor(repCnt, dtype=torch.long)
        pTensor = torch.tensor(repPos, dtype=torch.long)

        candScores = (
            paramsDict["alpha"] * (paramsDict["U"][uTensor][:, None, :] * paramsDict["V"][itTensor]).sum(dim=-1)
            + paramsDict["bi"][itTensor]
            + paramsDict["rc"][cTensor]
            + paramsDict["rp"][pTensor]
        )
        logits = torch.cat([(paramsDict["au"][uTensor] + paramsDict["c0"])[:, None], candScores], dim=1)
        probs = torch.softmax(logits, dim=1)

    return (
        probs[:, 1:].numpy(),
        logits[:, 1:].numpy(),
        np.repeat(1.0 - probs[:, :1].numpy(), 10, axis=1),
    )


def fitSoftmaxMfMps(
    numUsers: int,
    numItems: int,
    eventUsers: np.ndarray,
    eventItems: np.ndarray,
    eventChoices: np.ndarray,
    augUsers: np.ndarray,
    augItems: np.ndarray,
    initialU: np.ndarray,
    initialV: np.ndarray,
    lambdaReg: float = 1.0,
    lambdaBias: float = 1.0,
    learningRate: float = 0.005,
    numEpochs: int = 10,
    batchSize: int = 8192,
    maxNorm: float = 2.5,
    seedValue: int = 0,
) -> dict:
    """
    MPS-accelerated full-likelihood 11-way Softmax Matrix Factorization.
    Pairs impression-less history clicks with empirical candidate-pool negative sampling on GPU.
    """
    torch.manual_seed(seedValue)
    paramU = torch.nn.Parameter(torch.tensor(initialU, dtype=torch.float32, device=executionDevice))
    paramV = torch.nn.Parameter(torch.tensor(initialV, dtype=torch.float32, device=executionDevice))
    paramBi = torch.nn.Parameter(torch.zeros(numItems, dtype=torch.float32, device=executionDevice))
    paramAu = torch.nn.Parameter(torch.zeros(numUsers, dtype=torch.float32, device=executionDevice))
    paramC0 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=executionDevice))

    paramsDict = {"U": paramU, "V": paramV, "bi": paramBi, "au": paramAu, "c0": paramC0}
    optimizer = torch.optim.Adam(paramsDict.values(), lr=learningRate)

    euTensor = torch.tensor(eventUsers, dtype=torch.long, device=executionDevice)
    eiTensor = torch.tensor(eventItems, dtype=torch.long, device=executionDevice)
    eyTensor = torch.tensor(eventChoices, dtype=torch.long, device=executionDevice)

    numEvents = len(euTensor)
    numAug = 0 if augUsers is None else len(augUsers)
    if numAug > 0:
        auuTensor = torch.tensor(augUsers, dtype=torch.long, device=executionDevice)
        auiTensor = torch.tensor(augItems, dtype=torch.long, device=executionDevice)
        candidatePool = eiTensor.reshape(-1)

    numBatches = (numEvents + batchSize - 1) // batchSize
    augBatchSize = (numAug + numBatches - 1) // numBatches if numAug > 0 else 0
    totalSamples = numEvents + numAug

    for _ in range(numEpochs):
        permEvents = torch.randperm(numEvents, device=executionDevice)
        if numAug > 0:
            permAug = torch.randperm(numAug, device=executionDevice)
            negSamples = candidatePool[
                torch.randint(0, len(candidatePool), (numAug, 9), device=executionDevice)
            ]

        for batchIdx in range(numBatches):
            evSlice = permEvents[batchIdx * batchSize : (batchIdx + 1) * batchSize]
            uBatch = euTensor[evSlice]
            itBatch = eiTensor[evSlice]

            candScores = (paramU[uBatch][:, None, :] * paramV[itBatch]).sum(dim=-1) + paramBi[itBatch]
            logits = torch.cat([(paramAu[uBatch] + paramC0)[:, None], candScores], dim=1)
            loss = F.cross_entropy(logits, eyTensor[evSlice], reduction="sum")
            batchCount = len(evSlice)

            if numAug > 0:
                augSlice = permAug[batchIdx * augBatchSize : (batchIdx + 1) * augBatchSize]
                if len(augSlice) > 0:
                    augCand = torch.cat([auiTensor[augSlice, None], negSamples[augSlice]], dim=1)
                    augScores = (
                        paramU[auuTensor[augSlice]][:, None, :] * paramV[augCand]
                    ).sum(dim=-1) + paramBi[augCand]
                    loss = loss + F.cross_entropy(
                        augScores,
                        torch.zeros(len(augSlice), dtype=torch.long, device=executionDevice),
                        reduction="sum",
                    )
                    batchCount += len(augSlice)

            regLoss = (
                lambdaReg * ((paramU ** 2).sum() + (paramV ** 2).sum())
                + lambdaBias * ((paramBi ** 2).sum() + (paramAu ** 2).sum())
            ) * (batchCount / totalSamples)

            optimizer.zero_grad()
            ((loss + regLoss) / batchCount).backward()
            optimizer.step()

            if maxNorm is not None:
                with torch.no_grad():
                    for matParam in (paramU, paramV):
                        norms = matParam.norm(dim=1, keepdim=True) + 1e-9
                        matParam.mul_(torch.clamp(maxNorm / norms, max=1.0))

    return {k: v.detach().cpu() for k, v in paramsDict.items()}


def scoreSoftmaxMf(paramsDict: dict, userIndices: np.ndarray, itemSlates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes candidate probabilities, raw utilities, and event P(any click) from Softmax MF parameters."""
    with torch.no_grad():
        uTensor = torch.tensor(userIndices, dtype=torch.long)
        itTensor = torch.tensor(itemSlates, dtype=torch.long)
        candScores = (paramsDict["U"][uTensor][:, None, :] * paramsDict["V"][itTensor]).sum(dim=-1) + paramsDict["bi"][itTensor]
        logits = torch.cat([(paramsDict["au"][uTensor] + paramsDict["c0"])[:, None], candScores], dim=1)
        probs = torch.softmax(logits, dim=1)
    return probs[:, 1:].numpy(), candScores.numpy(), (1.0 - probs[:, 0]).numpy()


def computeImpressionFoldInScore(
    arraysBundle: dict,
    referenceRows: np.ndarray,
    queryRows: np.ndarray,
    itemEmbeddings: np.ndarray,
    numUsers: int,
) -> np.ndarray:
    """Computes dot product between user's mean past shown candidate embedding and each query candidate."""
    impVectors = np.zeros((numUsers, itemEmbeddings.shape[1]), dtype=np.float32)
    impCounts = np.zeros(numUsers, dtype=np.float32)
    np.add.at(
        impVectors,
        arraysBundle["user"][referenceRows],
        itemEmbeddings[arraysBundle["items"][referenceRows]].sum(axis=1),
    )
    np.add.at(impCounts, arraysBundle["user"][referenceRows], 10.0)
    impVectors /= np.maximum(impCounts, 1.0)[:, None]
    return np.einsum(
        "nd,nkd->nk",
        impVectors[arraysBundle["user"][queryRows]],
        itemEmbeddings[arraysBundle["items"][queryRows]],
    )


def computeBipartitePropagationScores(
    arraysBundle: dict,
    referenceRows: np.ndarray,
    queryRows: np.ndarray,
    clickLogFrame: pl.DataFrame,
    userEmbeddings: np.ndarray,
    itemEmbeddings: np.ndarray,
    numUsers: int,
    numItems: int,
) -> dict:
    """
    Computes 1-hop & 2-hop bipartite click-graph propagation features plus negative-exposure skip taste:
      - mfPropClickers: <U_u, mean U of item's clickers>
      - mfPropUserHist: <mean V of user's clicked items, V_i>
      - mfPropTwoHop:   <mean V of user's clicked items, mean U of item's clickers>
      - mfPropNegSkip:  <U_u, mean U of users who were shown item i and did NOT click it>
    """
    uniqueClicks = clickLogFrame.select("user", "item").unique()
    clickMat = sp.csr_matrix(
        (
            np.ones(uniqueClicks.height, dtype=np.float32),
            (uniqueClicks["user"].to_numpy(), uniqueClicks["item"].to_numpy()),
        ),
        shape=(numUsers, numItems),
    )
    itemClickCounts = np.asarray(clickMat.sum(axis=0)).ravel()
    userClickCounts = np.asarray(clickMat.sum(axis=1)).ravel()

    itemClickerTaste = (clickMat.T @ userEmbeddings) / (itemClickCounts[:, None] + 3.0)
    userHistoryTaste = (clickMat @ itemEmbeddings) / (userClickCounts[:, None] + 3.0)

    refUsers = np.repeat(arraysBundle["user"][referenceRows], 10)
    refItems = arraysBundle["items"][referenceRows].ravel()
    noClickMask = arraysBundle["clicked"][referenceRows].ravel() == 0

    noClickMat = sp.csr_matrix(
        (
            np.ones(noClickMask.sum(), dtype=np.float32),
            (refUsers[noClickMask], refItems[noClickMask]),
        ),
        shape=(numUsers, numItems),
    )
    noClickCounts = np.asarray(noClickMat.sum(axis=0)).ravel()
    negSkipTaste = (noClickMat.T @ userEmbeddings) / (noClickCounts[:, None] + 10.0)

    qUsers = arraysBundle["user"][queryRows]
    qItems = arraysBundle["items"][queryRows]

    uVec = userEmbeddings[qUsers]
    vVec = itemEmbeddings[qItems]
    iClickVec = itemClickerTaste[qItems]
    uHistVec = userHistoryTaste[qUsers]
    iNegVec = negSkipTaste[qItems]

    return {
        "mfPropClickers": np.einsum("ed,ecd->ec", uVec, iClickVec).astype(np.float32),
        "mfPropUserHist": np.einsum("ed,ecd->ec", uHistVec, vVec).astype(np.float32),
        "mfPropTwoHop": np.einsum("ed,ecd->ec", uHistVec, iClickVec).astype(np.float32),
        "mfPropNegSkip": np.einsum("ed,ecd->ec", uVec, iNegVec).astype(np.float32),
    }

