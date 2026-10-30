"""
MPS-Accelerated Out-of-Fold Multi-View Collaborative Filtering, Choice Refinement,
Softmax Matrix Factorization, and Bipartite Graph Propagation Service (outOfFoldMfService.py).

Combines:
  1. Multi-scale SVD user fold-in scores (svd96, rsvd16, t01k16, g16, g20, g28) strictly point-in-time.
  2. 11-way choice-likelihood refined SVD scores (refP, refS, refPany).
  3. Multi-rank (g16 + g20) Full-Likelihood Softmax MF out-of-fold features (mfP, mfS, mfPany, mfNull, mfIb, mfVnorm, mfUnorm).
  4. History cosine similarity (mfHcos) and candidate impression fold-in (mfImp).
  5. 5-way bipartite click/skip graph propagation (mfPropClickers, mfPropUserHist, mfPropTwoHop, mfPropNegSkip).
  6. Intra-slate choice margin (mfMargin2nd), log-sum-exp hurdle (mfLse), and choice Shannon entropy (mfSlateEntropy).
Strictly adheres to zero-underscore naming convention.
"""

import numpy as np
import polars as pl
import scipy.sparse as sp

from collaborativeFilteringService import (
    computeBipartitePropagationScores,
    computeImpressionFoldInScore,
    fitPointInTimeItemFactors,
    fitSoftmaxMfMps,
    refineChoiceFactorsMps,
    scoreRefinedChoiceFactors,
    scoreSoftmaxMf,
    scoreSvdFoldInEvents,
    svdVariants,
)
from commonConfig import ExecutionTimer
from pointInTimeFeaturesV7 import appendSlateRelativeFeatures, buildClickLog
from validationService import ValidationSplit

numFolds = 5
mfRanks = {"g16": 16, "g20": 20}
mfSeeds = [0, 1]


def assignEventFold(eventIndices: np.ndarray) -> np.ndarray:
    """Deterministic hash-based fold assignment for event indices."""
    return ((eventIndices.astype(np.int64) * 2654435761) % 1000003) % numFolds


def trainSingleMfView(
    arraysBundle: dict,
    trainRows: np.ndarray,
    clickLogFrame: pl.DataFrame,
    factorsDict: dict,
    baseName: str,
    numUsers: int,
    numItems: int,
    seedValue: int,
) -> dict:
    """Trains a single Softmax MF model initialized from global-component SVD factors."""
    initialV, itemWeights, _ = factorsDict[baseName]
    uniquePairs = clickLogFrame.select("user", "item").unique()
    clickMatrix = sp.csr_matrix(
        (np.ones(uniquePairs.height), (uniquePairs["user"].to_numpy(), uniquePairs["item"].to_numpy())),
        shape=(numUsers, numItems),
    )
    userDeg = np.asarray(clickMatrix.sum(axis=1)).ravel()
    itemDeg = np.asarray(clickMatrix.sum(axis=0)).ravel()

    initialU = np.asarray(
        (sp.diags(1.0 / np.sqrt(userDeg + 1e-9)) @ clickMatrix @ sp.diags(itemWeights)) @ initialV
    )
    initialU = initialU / (np.abs(initialU[userDeg > 0]).mean() + 1e-9) * 0.5
    initialV = initialV / (np.abs(initialV[itemDeg > 0]).mean() + 1e-9) * 0.5

    clickLabels = arraysBundle["clicked"][trainRows]
    hasClick = clickLabels.max(axis=1) == 1
    labelledClicks = pl.DataFrame({
        "user": arraysBundle["user"][trainRows][hasClick],
        "item": arraysBundle["items"][trainRows][hasClick, clickLabels[hasClick].argmax(axis=1)],
        "ts": arraysBundle["ts"][trainRows][hasClick],
    }).with_columns([
        pl.col(col).cast(clickLogFrame[col].dtype) for col in ("user", "item", "ts")
    ])

    extraHistoryClicks = clickLogFrame.select("user", "item", "ts").join(
        labelledClicks, on=["user", "item", "ts"], how="anti"
    )
    choices = np.where(hasClick, clickLabels.argmax(axis=1) + 1, 0)

    return fitSoftmaxMfMps(
        numUsers=numUsers,
        numItems=numItems,
        eventUsers=arraysBundle["user"][trainRows],
        eventItems=arraysBundle["items"][trainRows],
        eventChoices=choices,
        augUsers=extraHistoryClicks["user"].to_numpy(),
        augItems=extraHistoryClicks["item"].to_numpy(),
        initialU=initialU,
        initialV=initialV,
        lambdaReg=1.0,
        learningRate=0.005,
        numEpochs=10,
        maxNorm=2.5,
        seedValue=seedValue,
    )


def extractMfViewFeatures(
    paramsDict: dict,
    arraysBundle: dict,
    queryRows: np.ndarray,
    trainRows: np.ndarray,
    clickLogFrame: pl.DataFrame,
    numUsers: int,
    numItems: int,
) -> dict:
    """Extracts Softmax MF probabilities, utilities, history cosine, impression fold-in, and bipartite propagation."""
    probs, scores, probAny = scoreSoftmaxMf(
        paramsDict,
        arraysBundle["user"][queryRows],
        arraysBundle["items"][queryRows],
    )
    userEmb = paramsDict["U"].numpy()
    itemEmb = paramsDict["V"].numpy()

    normItems = itemEmb / (np.linalg.norm(itemEmb, axis=1, keepdims=True) + 1e-9)
    histMat = arraysBundle["hist"][queryRows]
    validHist = histMat < itemEmb.shape[0]
    histMeanVec = (normItems[np.where(validHist, histMat, 0)] * validHist[..., None]).sum(axis=1)
    histMeanVec /= np.linalg.norm(histMeanVec, axis=1, keepdims=True) + 1e-9

    qItems = arraysBundle["items"][queryRows]
    qUsers = arraysBundle["user"][queryRows]

    histCosine = np.where(
        validHist.any(axis=1)[:, None],
        np.einsum("ecd,ed->ec", normItems[qItems], histMeanVec),
        -2.0,
    )
    impFoldIn = computeImpressionFoldInScore(arraysBundle, trainRows, queryRows, itemEmb, numUsers)
    propScores = computeBipartitePropagationScores(
        arraysBundle, trainRows, queryRows, clickLogFrame, userEmb, itemEmb, numUsers, numItems
    )

    sortedScores = np.sort(scores, axis=1)
    topScore = sortedScores[:, -1:]
    secondScore = sortedScores[:, -2:-1]
    margin2nd = np.where(scores == topScore, topScore - secondScore, scores - topScore)

    maxScore = scores.max(axis=1, keepdims=True)
    logSumExp = maxScore + np.log(np.exp(scores - maxScore).sum(axis=1, keepdims=True) + 1e-9)

    relProbs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-9)
    safeRelProbs = np.clip(relProbs, 1e-9, 1.0)
    slateEntropy = -np.sum(safeRelProbs * np.log(safeRelProbs), axis=1, keepdims=True)

    return {
        "mfP": probs,
        "mfS": scores,
        "mfPany": np.repeat(probAny[:, None], 10, axis=1),
        "mfImp": impFoldIn,
        "mfHcos": histCosine,
        "mfNull": np.repeat((paramsDict["au"].numpy()[qUsers] + paramsDict["c0"].item())[:, None], 10, axis=1),
        "mfIb": paramsDict["bi"].numpy()[qItems],
        "mfVnorm": np.linalg.norm(itemEmb[qItems], axis=2),
        "mfUnorm": np.repeat(np.linalg.norm(userEmb[qUsers], axis=1)[:, None], 10, axis=1),
        "mfMargin2nd": margin2nd,
        "mfLse": np.repeat(logSumExp, 10, axis=1),
        "mfSlateEntropy": np.repeat(slateEntropy, 10, axis=1),
        **propScores,
    }


def buildOutOfFoldCollaborativeFeatures(
    splitObj: ValidationSplit,
    eventsFrame: pl.DataFrame,
    candidatesFrame: pl.DataFrame,
    arraysBundle: dict,
) -> pl.DataFrame:
    """
    Builds unified out-of-fold SVD, Choice Refinement, Softmax MF, and Bipartite Graph Propagation
    features for all fit events and holdout events of the given split.
    """
    numUsers = int(arraysBundle["n_users"])
    numItems = int(arraysBundle["n_items"])
    cutoff = splitObj.cutoffTimestamp
    holdoutRows = np.sort(splitObj.holdoutEvents.to_numpy())
    fitEventSet = set(splitObj.fitEvents.to_list())

    labelledEvents = eventsFrame.filter(~pl.col("is_eval") & (pl.col("ts") < cutoff)).select(
        "event_idx", "user", "ts"
    )
    labelledCandidates = candidatesFrame.join(labelledEvents, on="event_idx").with_columns(
        pl.col("clicked").cast(pl.Int32).alias("c")
    )
    observableEvents = eventsFrame.filter(
        (pl.col("ts") < cutoff) | pl.col("event_idx").is_in(splitObj.holdoutEvents.implode())
    )
    fullClickLog = buildClickLog(observableEvents, labelledCandidates).filter(pl.col("ts") < cutoff)

    worldRows = np.sort(labelledEvents["event_idx"].to_numpy())
    foldIds = assignEventFold(worldRows)
    numModels = len(mfRanks) * len(mfSeeds)

    outputParts = []

    for foldKey in list(range(numFolds)) + ["ref"]:
        if foldKey == "ref":
            trainRows = worldRows
            queryRows = holdoutRows
            foldClickLog = fullClickLog
        else:
            trainRows = worldRows[foldIds != foldKey]
            rawQueryRows = worldRows[foldIds == foldKey]
            queryRows = np.array([r for r in rawQueryRows if r in fitEventSet], dtype=np.int32)

            foldClicks = arraysBundle["clicked"][rawQueryRows]
            hasClick = foldClicks.max(axis=1) == 1
            droppedClicks = pl.DataFrame({
                "user": arraysBundle["user"][rawQueryRows][hasClick],
                "item": arraysBundle["items"][rawQueryRows][hasClick, foldClicks[hasClick].argmax(axis=1)],
                "ts": arraysBundle["ts"][rawQueryRows][hasClick],
            }).with_columns([
                pl.col(col).cast(fullClickLog[col].dtype) for col in ("user", "item", "ts")
            ])
            foldClickLog = fullClickLog.join(droppedClicks, on=["user", "item", "ts"], how="anti")

        with ExecutionTimer(
            f"OOF CF+MF {splitObj.splitName} fold={foldKey} train={len(trainRows):,} score={len(queryRows):,}"
        ):
            factorsDict = fitPointInTimeItemFactors(foldClickLog, numUsers, numItems)
            queryEventsFrame = eventsFrame.join(
                pl.DataFrame({"event_idx": queryRows}), on="event_idx"
            ).sort("event_idx")
            queryCandidates = arraysBundle["items"][queryRows]

            foldScores = scoreSvdFoldInEvents(
                queryEventsFrame, queryCandidates, foldClickLog, factorsDict, numItems
            )

            uniqueClicks = foldClickLog.select("user", "item").unique()
            clickMat = sp.csr_matrix(
                (np.ones(uniqueClicks.height), (uniqueClicks["user"].to_numpy(), uniqueClicks["item"].to_numpy())),
                shape=(numUsers, numItems),
            )
            userDeg = np.asarray(clickMat.sum(axis=1)).ravel()
            initV16, weights16, _ = factorsDict["g16"]
            initU16 = np.asarray(
                (sp.diags(1.0 / np.sqrt(userDeg + 1e-9)) @ clickMat @ sp.diags(weights16)) @ initV16
            )
            refinedParams = refineChoiceFactorsMps(arraysBundle, trainRows, initU16, initV16)
            foldScores["refP"], foldScores["refS"], foldScores["refPany"] = scoreRefinedChoiceFactors(
                refinedParams, arraysBundle, queryRows
            )

            accumulatedMf = None
            for baseName in mfRanks:
                for seedVal in mfSeeds:
                    mfParams = trainSingleMfView(
                        arraysBundle,
                        trainRows,
                        foldClickLog,
                        factorsDict,
                        baseName,
                        numUsers,
                        numItems,
                        seedVal,
                    )
                    mfFeats = extractMfViewFeatures(
                        mfParams,
                        arraysBundle,
                        queryRows,
                        trainRows,
                        foldClickLog,
                        numUsers,
                        numItems,
                    )
                    if accumulatedMf is None:
                        accumulatedMf = mfFeats
                    else:
                        accumulatedMf = {k: accumulatedMf[k] + mfFeats[k] for k in accumulatedMf}

            for keyName, valArray in accumulatedMf.items():
                foldScores[keyName] = valArray / float(numModels)

            outputParts.append(
                pl.DataFrame({
                    "event_idx": np.repeat(queryRows, 10).astype(np.int32),
                    "item": queryCandidates.ravel().astype(np.int32),
                    **{k: v.ravel().astype(np.float32) for k, v in foldScores.items()},
                })
            )

    combinedFrame = pl.concat(outputParts).sort("event_idx", "item")
    relativeTargets = (
        [v[0] for v in svdVariants]
        + ["refS", "mfS", "mfP", "mfImp", "mfHcos", "mfPropClickers", "mfPropUserHist", "mfPropTwoHop", "mfPropNegSkip"]
    )
    return appendSlateRelativeFeatures(combinedFrame, relativeTargets)

