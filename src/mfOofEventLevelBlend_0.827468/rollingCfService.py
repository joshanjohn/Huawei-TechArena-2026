"""
MPS-Accelerated Rolling Point-in-Time Collaborative Filtering & Softmax MF Service (rollingCfService.py).
Mirrors cf_features.py (--set=6) from mfOofEventLevelBlend_0.827426 using GPU acceleration:
  - Fit events on day d are scored strictly using item factors and Softmax MF models fit on clicks < start of day d.
  - Holdout events are scored strictly using item factors and Softmax MF models fit on clicks < cutoff C.
This eliminates any future-day user click leakage in training rows and pairs with 5-fold OOF features (oof_*)
exactly as in the E16 ([base, cf6, oofp]) architecture.
Strictly adheres to zero-underscore naming convention.
"""

import numpy as np
import polars as pl
import scipy.sparse as sp

from collaborativeFilteringService import (
    computeImpressionFoldInScore,
    fitPointInTimeItemFactors,
    fitSoftmaxMfMps,
    refineChoiceFactorsMps,
    scoreRefinedChoiceFactors,
    scoreSoftmaxMf,
    scoreSvdFoldInEvents,
    svdVariants,
)
from commonConfig import ExecutionTimer, secondsPerDay, trainStartTimestamp
from pointInTimeFeatures import appendSlateRelativeFeatures, buildClickLog
from validationService import ValidationSplit

rollingMfBases = ["g16", "g20"]
rollingMfSeeds = [0, 1]


def computeRollingMfGroupFeatures(
    arraysBundle: dict,
    trainRows: np.ndarray,
    queryRows: np.ndarray,
    clickLogFrame: pl.DataFrame,
    labelledFrame: pl.DataFrame,
    fitBeforeTs: int,
    baseFactorsTuple: tuple,
    userClickMat: sp.csr_matrix,
    userDegrees: np.ndarray,
    numUsers: int,
    numItems: int,
) -> dict:
    """Fits full-likelihood Softmax MF strictly before fitBeforeTs and scores queryRows."""
    initV, weightsI, _ = baseFactorsTuple
    itemDegrees = np.asarray(userClickMat.sum(axis=0)).ravel()
    initU = np.asarray(
        (sp.diags(1.0 / np.sqrt(userDegrees + 1e-9)) @ userClickMat @ sp.diags(weightsI)) @ initV
    )
    initU = initU / (np.abs(initU[userDegrees > 0]).mean() + 1e-9) * 0.5
    initV = initV / (np.abs(initV[itemDegrees > 0]).mean() + 1e-9) * 0.5

    labelledClicks = labelledFrame.filter(
        (pl.col("c") == 1) & (pl.col("ts") < fitBeforeTs)
    ).select("user", "item", "ts")
    extraClicks = (
        clickLogFrame.filter(pl.col("ts") < fitBeforeTs)
        .select("user", "item", "ts")
        .join(labelledClicks, on=["user", "item", "ts"], how="anti")
    )

    clickMat = arraysBundle["clicked"][trainRows]
    choices = np.where(clickMat.max(axis=1) == 1, clickMat.argmax(axis=1) + 1, 0)

    seedOutputs = []
    for seedVal in rollingMfSeeds:
        paramsDict = fitSoftmaxMfMps(
            numUsers=numUsers,
            numItems=numItems,
            eventUsers=arraysBundle["user"][trainRows],
            eventItems=arraysBundle["items"][trainRows],
            eventChoices=choices,
            augUsers=extraClicks["user"].to_numpy(),
            augItems=extraClicks["item"].to_numpy(),
            initialU=initU,
            initialV=initV,
            lambdaReg=1.0,
            learningRate=0.005,
            numEpochs=10,
            maxNorm=2.5,
            seedValue=seedVal,
        )
        probs, scores, probAny = scoreSoftmaxMf(
            paramsDict,
            arraysBundle["user"][queryRows],
            arraysBundle["items"][queryRows],
        )
        impScore = computeImpressionFoldInScore(
            arraysBundle, trainRows, queryRows, paramsDict["V"].numpy(), numUsers
        )
        seedOutputs.append((probs, scores, probAny, impScore))

    meanP = np.mean([o[0] for o in seedOutputs], axis=0)
    meanS = np.mean([o[1] for o in seedOutputs], axis=0)
    meanPany = np.mean([o[2] for o in seedOutputs], axis=0)
    meanImp = np.mean([o[3] for o in seedOutputs], axis=0)

    return {
        "cfMfP": meanP,
        "cfMfS": meanS,
        "cfMfPany": np.repeat(meanPany[:, None], 10, axis=1),
        "cfMfImp": meanImp,
    }


def buildRollingCollaborativeFeatures(
    splitObj: ValidationSplit,
    eventsFrame: pl.DataFrame,
    candidatesFrame: pl.DataFrame,
    arraysBundle: dict,
) -> pl.DataFrame:
    """
    Builds rolling day-by-day point-in-time collaborative filtering features (CF_SETS['6'])
    using MPS acceleration.
    """
    numUsers = int(arraysBundle["n_users"])
    numItems = int(arraysBundle["n_items"])
    cutoff = splitObj.cutoffTimestamp
    holdoutSeries = splitObj.holdoutEvents

    labelledEvents = eventsFrame.filter(~pl.col("is_eval") & (pl.col("ts") < cutoff)).select(
        "event_idx", "user", "ts"
    )
    labelledCandidates = candidatesFrame.join(labelledEvents, on="event_idx").with_columns(
        pl.col("clicked").cast(pl.Int32).alias("c")
    )
    observableEvents = eventsFrame.filter(
        (pl.col("ts") < cutoff) | pl.col("event_idx").is_in(holdoutSeries.implode())
    )
    clickLogFrame = buildClickLog(observableEvents, labelledCandidates).filter(pl.col("ts") < cutoff)

    fitEventsFrame = eventsFrame.join(splitObj.fitEvents.to_frame(), on="event_idx")
    dayStarts = sorted({
        int(trainStartTimestamp + ((tsVal - trainStartTimestamp) // secondsPerDay) * secondsPerDay)
        for tsVal in fitEventsFrame["ts"].unique().to_list()
    })

    dayGroups = []
    for dayStart in dayStarts:
        dayGroups.append((
            dayStart,
            fitEventsFrame.filter((pl.col("ts") >= dayStart) & (pl.col("ts") < dayStart + secondsPerDay)),
        ))
    dayGroups.append((cutoff, eventsFrame.join(holdoutSeries.to_frame(), on="event_idx")))

    groupParts = []
    for fitBeforeTs, queryEvents in dayGroups:
        with ExecutionTimer(
            f"Rolling CF6 {splitObj.splitName} fitBefore={fitBeforeTs} events={queryEvents.height:,}"
        ):
            subClickLog = clickLogFrame.filter(pl.col("ts") < fitBeforeTs)
            factorsDict = fitPointInTimeItemFactors(subClickLog, numUsers, numItems)

            queryEvents = queryEvents.sort("event_idx")
            queryRows = queryEvents["event_idx"].to_numpy()
            queryItems = arraysBundle["items"][queryRows]

            svdScores = scoreSvdFoldInEvents(
                queryEvents, queryItems, clickLogFrame, factorsDict, numItems
            )
            groupScores = {f"cf{k.capitalize()}": v for k, v in svdScores.items()}

            uniqueClicks = subClickLog.select("user", "item").unique()
            userClickMat = sp.csr_matrix(
                (
                    np.ones(uniqueClicks.height),
                    (uniqueClicks["user"].to_numpy(), uniqueClicks["item"].to_numpy()),
                ),
                shape=(numUsers, numItems),
            )
            userDeg = np.asarray(userClickMat.sum(axis=1)).ravel()
            trainRows = np.sort(
                labelledEvents.filter(pl.col("ts") < fitBeforeTs)["event_idx"].to_numpy()
            )

            initV16, weights16, _ = factorsDict["g16"]
            initU16 = np.asarray(
                (sp.diags(1.0 / np.sqrt(userDeg + 1e-9)) @ userClickMat @ sp.diags(weights16))
                @ initV16
            )
            refinedParams = refineChoiceFactorsMps(arraysBundle, trainRows, initU16, initV16)
            groupScores["cfRefP"], groupScores["cfRefS"], groupScores["cfRefPany"] = (
                scoreRefinedChoiceFactors(refinedParams, arraysBundle, queryRows)
            )

            mfParts = [
                computeRollingMfGroupFeatures(
                    arraysBundle,
                    trainRows,
                    queryRows,
                    clickLogFrame,
                    labelledCandidates,
                    fitBeforeTs,
                    factorsDict[baseKey],
                    userClickMat,
                    userDeg,
                    numUsers,
                    numItems,
                )
                for baseKey in rollingMfBases
            ]
            for mfKey in mfParts[0]:
                groupScores[mfKey] = np.mean([part[mfKey] for part in mfParts], axis=0)

            groupParts.append(
                pl.DataFrame({
                    "event_idx": np.repeat(queryRows, 10).astype(np.int32),
                    "item": queryItems.ravel().astype(np.int32),
                    **{k: v.ravel().astype(np.float32) for k, v in groupScores.items()},
                })
            )

    combinedRolling = pl.concat(groupParts).sort("event_idx", "item")
    relativeCols = [f"cf{v[0].capitalize()}" for v in svdVariants] + ["cfRefS", "cfMfS", "cfMfImp"]
    return appendSlateRelativeFeatures(combinedRolling, relativeCols)
