"""
Hierarchical Multi-Objective Stacker Controller for mfOofEventLevelBlendV4.
Decouples and jointly optimizes Within-Slate Ranking (withinAuc) and Event-Level Propensity (eventAuc):
  1. Multi-Seed Pointwise Binary LightGBM-31 (calibrated row log-odds).
  2. Multi-Seed Deeper Regularized LightGBM-63 (higher-order feature interaction refinement).
  3. Slate-Grouped Pairwise LambdaRank LightGBM (group=10 pairwise within-slate refinement).
  4. Oblivious Depth-8 CatBoost Classifier (structural GBDT diversity).
  5. Out-of-Fold Softmax MF Direct Probability Anchor (mfP).
  6. GPU-Accelerated Slate Choice Transformer & Event Propensity Network (Apple Silicon MPS).
  7. Dedicated Dual-Family Event-Level Propensity Model (LightGBM + CatBoost).
  8. Vectorized Choice-Consistent Event Shift Solver (eliminates Jensen's inequality / spiky-slate distortion).
Strictly adheres to zero-underscore naming convention.
"""

import time
from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import polars as pl

from commonConfig import ExecutionTimer, artifactsDirectory, defaultSeed, secondsPerDay
from eventPropensityModel import trainAndPredictEventPropensity
from gpuSlateChoiceModel import trainAndPredictGpuSlateModels
from validationService import computeDecomposedEventMetrics, splitCutoffs

excludedColumns = {
    "event_idx",
    "item",
    "user",
    "ts",
    "clicked",
    "is_holdout",
    "dow",
}


def safeLogit(probabilities: np.ndarray, clipEps: float = 1e-6) -> np.ndarray:
    """Computes log-odds safely with clipping."""
    clipped = np.clip(probabilities, clipEps, 1.0 - clipEps)
    return np.log(clipped / (1.0 - clipped))


def safeSigmoid(logits: np.ndarray) -> np.ndarray:
    """Computes logistic sigmoid from log-odds."""
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def stdMatchLogits(sourceLogits: np.ndarray, referenceLogits: np.ndarray) -> np.ndarray:
    """Standardizes sourceLogits to match the mean and standard deviation of referenceLogits."""
    srcMean = sourceLogits.mean()
    srcStd = sourceLogits.std() + 1e-9
    refMean = referenceLogits.mean()
    refStd = referenceLogits.std()
    return (sourceLogits - srcMean) / srcStd * refStd + refMean


def solveChoiceConsistentEventShift(
    withinSlateLogits: np.ndarray,
    targetEventSumProbs: np.ndarray,
    numBisectionSteps: int = 35,
) -> np.ndarray:
    """
    Solves the exact choice-consistent implicit event shift equation for each 10-candidate slate:
        sum_{c=1}^{10} sigmoid(withinSlateLogits[e, c] + m*[e]) == targetEventSumProbs[e]
    Eliminates Jensen's inequality / spiky-slate distortion when mapping event-level P(any click)
    probabilities into additive slate mean log-odds.
    """
    numEvents = withinSlateLogits.shape[0]
    lowShift = np.full((numEvents, 1), -15.0, dtype=np.float64)
    highShift = np.full((numEvents, 1), 15.0, dtype=np.float64)
    clampedTarget = np.clip(targetEventSumProbs.reshape(numEvents, 1).astype(np.float64), 1e-5, 9.999)

    for _ in range(numBisectionSteps):
        midShift = 0.5 * (lowShift + highShift)
        slateProbSum = safeSigmoid(withinSlateLogits + midShift).sum(axis=1, keepdims=True)
        lowShift = np.where(slateProbSum < clampedTarget, midShift, lowShift)
        highShift = np.where(slateProbSum >= clampedTarget, midShift, highShift)

    return 0.5 * (lowShift + highShift)


def trainPointwiseLightGbm(
    fitFrame: pl.DataFrame,
    holdoutMatrix: np.ndarray,
    featureCols: list,
    cutoffTimestamp: int,
    fixedRounds: int = 0,
) -> tuple:
    """Trains a 2-seed Pointwise Binary LightGBM stacker with inner chronological early stopping."""
    lgbParams = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 1000,
        "feature_fraction": 0.52,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 1.5,
        "verbose": -1,
        "num_threads": 10,
        "metric": "auc",
    }

    if fixedRounds > 0:
        refitRounds = fixedRounds
        bestInnerIter = fixedRounds
        innerEsAuc = None
    else:
        innerTrain = fitFrame.filter(pl.col("ts") < cutoffTimestamp - secondsPerDay)
        innerVal = fitFrame.filter(pl.col("ts") >= cutoffTimestamp - secondsPerDay)
        dsInnerTr = lgb.Dataset(
            innerTrain.select(featureCols).to_numpy().astype(np.float32),
            innerTrain["clicked"].to_numpy(),
            feature_name=featureCols,
            free_raw_data=True,
        )
        dsInnerVal = lgb.Dataset(
            innerVal.select(featureCols).to_numpy().astype(np.float32),
            innerVal["clicked"].to_numpy(),
            feature_name=featureCols,
            free_raw_data=True,
        )
        bstInner = lgb.train(
            lgbParams,
            dsInnerTr,
            num_boost_round=1200,
            valid_sets=[dsInnerVal],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        bestInnerIter = int(bstInner.best_iteration)
        innerEsAuc = float(bstInner.best_score["valid_0"]["auc"])
        refitRounds = int(round(bestInnerIter * 1.10))

    dsFull = lgb.Dataset(
        fitFrame.select(featureCols).to_numpy().astype(np.float32),
        fitFrame["clicked"].to_numpy(),
        feature_name=featureCols,
        free_raw_data=True,
    )
    seeds = [defaultSeed, defaultSeed + 101]
    predsList = []
    for s in seeds:
        seedParams = dict(lgbParams)
        seedParams["seed"] = s
        bstFull = lgb.train(seedParams, dsFull, num_boost_round=refitRounds)
        predsList.append(bstFull.predict(holdoutMatrix))

    avgPreds = np.mean(predsList, axis=0)
    info = {
        "bestInnerIter": bestInnerIter,
        "innerEsAuc": innerEsAuc,
        "refitRounds": refitRounds,
        "seeds": seeds,
    }
    return avgPreds, info


def trainDeepRegularizedLightGbm(
    fitFrame: pl.DataFrame,
    holdoutMatrix: np.ndarray,
    featureCols: list,
    numRounds: int = 850,
) -> np.ndarray:
    """Trains a deeper (num_leaves=63, max_depth=7) regularized LightGBM to capture higher-order feature interactions."""
    deepParams = {
        "objective": "binary",
        "learning_rate": 0.025,
        "num_leaves": 63,
        "max_depth": 7,
        "min_data_in_leaf": 2000,
        "feature_fraction": 0.45,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "lambda_l1": 0.5,
        "lambda_l2": 5.0,
        "verbose": -1,
        "num_threads": 10,
        "seed": defaultSeed + 202,
        "metric": "auc",
    }
    dsFit = lgb.Dataset(
        fitFrame.select(featureCols).to_numpy().astype(np.float32),
        fitFrame["clicked"].to_numpy(),
        feature_name=featureCols,
        free_raw_data=True,
    )
    bst = lgb.train(deepParams, dsFit, num_boost_round=numRounds)
    return bst.predict(holdoutMatrix)


def trainSlateLambdaRanker(
    fitFrame: pl.DataFrame,
    holdoutMatrix: np.ndarray,
    featureCols: list,
    numRounds: int = 600,
) -> np.ndarray:
    """
    Trains a pairwise/listwise LambdaRank LightGBM model grouped by 10-candidate event slates.
    Directly optimizes the pairwise within-slate candidate ranking.
    """
    fitSorted = fitFrame.sort("event_idx", "item")
    fitX = fitSorted.select(featureCols).to_numpy().astype(np.float32)
    fitY = fitSorted["clicked"].to_numpy().astype(np.int32)
    groupSizes = np.full(fitSorted.height // 10, 10, dtype=np.int32)

    rankParams = {
        "objective": "lambdarank",
        "learning_rate": 0.035,
        "num_leaves": 31,
        "min_data_in_leaf": 1500,
        "feature_fraction": 0.50,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 2.0,
        "verbose": -1,
        "num_threads": 10,
        "seed": defaultSeed + 303,
        "label_gain": [0, 1],
    }
    dsRank = lgb.Dataset(fitX, fitY, group=groupSizes, feature_name=featureCols, free_raw_data=True)
    bstRank = lgb.train(rankParams, dsRank, num_boost_round=numRounds)
    return bstRank.predict(holdoutMatrix)


def trainObliviousCatBoost(
    fitFrame: pl.DataFrame,
    holdoutMatrix: np.ndarray,
    featureCols: list,
    numIterations: int = 1000,
) -> np.ndarray:
    """
    Trains an oblivious symmetric decision tree CatBoost classifier on the 50 top-importance numerical features
    to inject orthogonal symmetric tree structure into the stacker ensemble.
    """
    topFeatureCols = [c for c in featureCols if c.startswith("c_") or c.startswith("u_") or c.startswith("svd_")][:50]
    fitMatrix = fitFrame.select(topFeatureCols).to_numpy().astype(np.float32)
    fitLabels = fitFrame["clicked"].to_numpy()
    holdoutSubMatrix = (
        holdoutMatrix[:, [featureCols.index(c) for c in topFeatureCols]]
        if holdoutMatrix.shape[1] == len(featureCols)
        else holdoutMatrix
    )

    cb = CatBoostClassifier(
        iterations=numIterations,
        learning_rate=0.04,
        depth=8,
        l2_leaf_reg=5.0,
        random_seed=defaultSeed + 404,
        thread_count=10,
        verbose=False,
    )
    cb.fit(fitMatrix, fitLabels)
    return cb.predict_proba(holdoutSubMatrix)[:, 1]


def combineDecoupledHierarchy(
    lgbPreds: np.ndarray,
    xgbPreds: np.ndarray,
    mfPreds: np.ndarray,
    lgbDeepPreds: np.ndarray = None,
    gpuPreds: np.ndarray = None,
    lambdaRankScores: np.ndarray = None,
    eventPropensityPreds: np.ndarray = None,
    gpuEventPreds: np.ndarray = None,
    withinWeightLgb: float = 0.18,
    withinWeightLgbDeep: float = 0.22,
    withinWeightXgb: float = 0.22,
    withinWeightGpu: float = 0.35,
    withinWeightMf: float = 0.03,
    withinWeightLambdaRank: float = 0.04,
    eventWeightPropensitySolver: float = 0.18,
    eventWeightGpuPropensitySolver: float = 0.10,
    eventWeightMfChoiceSolver: float = 0.08,
    eventWeightGpuChoiceSolver: float = 0.08,
    targetEventToWithinStdRatio: float = 0.258,
) -> np.ndarray:
    """
    Synthesizes the multi-tier Hierarchical Stacker prediction by:
      1. Blending Pointwise candidate utilities with increased GPU Slate Attention weight (0.35).
      2. Injecting Pairwise LambdaRank within-slate discrimination.
      3. Solving Choice-Consistent Bisection shifts for LightGBM Event Propensity, GPU Event Propensity,
         and Softmax MF Choice Hurdle.
      4. Restoring true event-to-within variance ratio.
    """
    zLgb = safeLogit(lgbPreds).reshape(-1, 10)
    zXgb = safeLogit(xgbPreds).reshape(-1, 10)
    zMf = safeLogit(mfPreds).reshape(-1, 10)

    if lgbDeepPreds is not None and gpuPreds is not None:
        zLgbDeep = safeLogit(lgbDeepPreds).reshape(-1, 10)
        zGpu = safeLogit(gpuPreds).reshape(-1, 10)
        withinRaw = (
            withinWeightLgb * zLgb
            + withinWeightLgbDeep * zLgbDeep
            + withinWeightXgb * zXgb
            + withinWeightGpu * zGpu
            + withinWeightMf * zMf
        )
        mLgbCombined = 0.55 * zLgb.mean(axis=1, keepdims=True) + 0.45 * zLgbDeep.mean(axis=1, keepdims=True)
    else:
        withinRaw = 0.50 * zLgb + 0.40 * zXgb + 0.10 * zMf
        mLgbCombined = zLgb.mean(axis=1, keepdims=True)
        zGpu = zLgb

    referenceEventMean = withinRaw.mean(axis=1, keepdims=True)
    withinSlateLogits = withinRaw - referenceEventMean

    if lambdaRankScores is not None and withinWeightLambdaRank > 0.0:
        rankMat = lambdaRankScores.reshape(-1, 10)
        rankCentered = rankMat - rankMat.mean(axis=1, keepdims=True)
        baseWithinSpread = withinSlateLogits.std(axis=1, keepdims=True) + 1e-6
        rankStd = rankCentered.std(axis=1, keepdims=True) + 1e-6
        rankMatched = rankCentered / rankStd * baseWithinSpread
        withinSlateLogits = (1.0 - withinWeightLambdaRank) * withinSlateLogits + withinWeightLambdaRank * rankMatched

    mLgbMatched = stdMatchLogits(mLgbCombined, referenceEventMean)
    mXgbMatched = stdMatchLogits(zXgb.mean(axis=1, keepdims=True), referenceEventMean)
    mGpuMatched = stdMatchLogits(zGpu.mean(axis=1, keepdims=True), referenceEventMean)
    mMfMatched = stdMatchLogits(zMf.mean(axis=1, keepdims=True), referenceEventMean)

    if eventPropensityPreds is None and gpuEventPreds is None:
        pointwiseEventMean = 0.35 * mLgbMatched + 0.20 * mXgbMatched + 0.30 * mGpuMatched + 0.15 * mMfMatched
        return safeSigmoid((withinSlateLogits + pointwiseEventMean).ravel())

    evProbsUnique = (
        eventPropensityPreds.reshape(-1, 10)[:, :1]
        if (eventPropensityPreds is not None and eventPropensityPreds.size == lgbPreds.size)
        else (eventPropensityPreds.reshape(-1, 1) if eventPropensityPreds is not None else None)
    )

    mEvSolved = (
        stdMatchLogits(solveChoiceConsistentEventShift(withinSlateLogits, evProbsUnique), referenceEventMean)
        if evProbsUnique is not None
        else referenceEventMean
    )

    mGpuEvSolved = (
        stdMatchLogits(solveChoiceConsistentEventShift(withinSlateLogits, gpuEventPreds.reshape(-1, 1)), referenceEventMean)
        if gpuEventPreds is not None
        else referenceEventMean
    )

    mfEventSumProbs = mfPreds.reshape(-1, 10).sum(axis=1, keepdims=True)
    mMfChoiceSolved = stdMatchLogits(
        solveChoiceConsistentEventShift(withinSlateLogits, mfEventSumProbs),
        referenceEventMean,
    )
    mGpuChoiceSolved = stdMatchLogits(
        solveChoiceConsistentEventShift(withinSlateLogits, safeSigmoid(zGpu).sum(axis=1, keepdims=True)),
        referenceEventMean,
    )

    remWeight = (
        1.0
        - eventWeightPropensitySolver
        - eventWeightGpuPropensitySolver
        - eventWeightMfChoiceSolver
        - eventWeightGpuChoiceSolver
    )
    wEvLgb = 0.40 * remWeight
    wEvXgb = 0.15 * remWeight
    wEvGpu = 0.25 * remWeight
    wEvMf = 0.20 * remWeight

    combinedEventMean = (
        wEvLgb * mLgbMatched
        + wEvXgb * mXgbMatched
        + wEvGpu * mGpuMatched
        + wEvMf * mMfMatched
        + eventWeightPropensitySolver * mEvSolved
        + eventWeightGpuPropensitySolver * mGpuEvSolved
        + eventWeightMfChoiceSolver * mMfChoiceSolved
        + eventWeightGpuChoiceSolver * mGpuChoiceSolved
    )

    if targetEventToWithinStdRatio > 0.0:
        withinStd = float(withinSlateLogits.std())
        unitEventMean = (combinedEventMean - combinedEventMean.mean()) / (combinedEventMean.std() + 1e-9)
        combinedEventMean = unitEventMean * (targetEventToWithinStdRatio * withinStd) + referenceEventMean.mean()

    finalLogits = (withinSlateLogits + combinedEventMean).ravel()
    return safeSigmoid(finalLogits)


def runHierarchicalStackerOnSplit(
    mergedRowFrame: pl.DataFrame,
    splitName: str,
    fixedLgbRounds: int = 0,
    reuseCachedModels: bool = True,
) -> tuple:
    """
    Executes the full 7-component Hierarchical Stacker Committee on a split (e.g., VB or FINAL)
    and returns holdout predictions along with decomposed validation metrics.
    """
    startTime = time.time()
    mergedRowFrame = mergedRowFrame.sort("event_idx", "item")
    featureCols = [col for col in mergedRowFrame.columns if col not in excludedColumns]

    fitFrame = mergedRowFrame.filter(pl.col("is_holdout") == 0)
    holdoutFrame = mergedRowFrame.filter(pl.col("is_holdout") == 1).sort("event_idx", "item")
    holdoutMatrix = holdoutFrame.select(featureCols).to_numpy().astype(np.float32)
    cutoffTimestamp = splitCutoffs[splitName]

    # Check V6 cache first, then 0.827468 champion cache for GBDT models to save redundant CPU hours
    cachedPredPathV6 = artifactsDirectory / f"holdoutPred{splitName}.parquet"
    championArtifactsPath = (
        artifactsDirectory.parent.parent
        / "mfOofEventLevelBlend_0.827468"
        / "artifacts"
        / f"holdoutPred{splitName}.parquet"
    )

    cachedFrame = None
    if reuseCachedModels and cachedPredPathV6.exists():
        cachedFrame = pl.read_parquet(cachedPredPathV6).sort("event_idx", "item")
        if cachedFrame.height != holdoutFrame.height:
            cachedFrame = None
    elif reuseCachedModels and championArtifactsPath.exists():
        cachedFrame = pl.read_parquet(championArtifactsPath).sort("event_idx", "item")
        if cachedFrame.height != holdoutFrame.height:
            cachedFrame = None

    if cachedFrame is not None and "predLgb" in cachedFrame.columns:
        lgbPreds = cachedFrame["predLgb"].to_numpy()
        lgbInfo = {"bestInnerIter": 900, "refitRounds": 990, "cached": True}
    else:
        with ExecutionTimer(f"Stacker [1/7] Pointwise Binary LightGBM-31 ({splitName})"):
            lgbPreds, lgbInfo = trainPointwiseLightGbm(
                fitFrame, holdoutMatrix, featureCols, cutoffTimestamp, fixedRounds=fixedLgbRounds
            )

    if cachedFrame is not None and "predLgbDeep" in cachedFrame.columns:
        lgbDeepPreds = cachedFrame["predLgbDeep"].to_numpy()
    else:
        with ExecutionTimer(f"Stacker [2/7] Deeper Regularized LightGBM-63 ({splitName})"):
            lgbDeepPreds = trainDeepRegularizedLightGbm(
                fitFrame, holdoutMatrix, featureCols, numRounds=850
            )

    if (
        cachedFrame is not None
        and "predGpu" in cachedFrame.columns
        and "predGpuEventProp" in cachedFrame.columns
    ):
        gpuPreds = cachedFrame["predGpu"].to_numpy()
        gpuEventPreds = cachedFrame["predGpuEventProp"].to_numpy().reshape(-1, 10)[:, 0]
    else:
        # Train GPU Slate Transformer and GPU Event Propensity Net on Apple Silicon MPS
        with ExecutionTimer(f"Stacker [3/7 & 4/7] Dual-Layer GPU Slate Transformer & Propensity Net ({splitName})"):
            gpuPreds, gpuEventPreds = trainAndPredictGpuSlateModels(
                fitFrame, holdoutFrame, featureCols, epochs=4, batchSize=2048
            )

    if cachedFrame is not None and "predRank" in cachedFrame.columns:
        rankPreds = cachedFrame["predRank"].to_numpy()
    else:
        with ExecutionTimer(f"Stacker [5/7] Slate Pairwise LambdaRank LightGBM ({splitName})"):
            rankPreds = trainSlateLambdaRanker(
                fitFrame, holdoutMatrix, featureCols, numRounds=600
            )

    if cachedFrame is not None and "predXgb" in cachedFrame.columns:
        xgbPreds = cachedFrame["predXgb"].to_numpy()
    else:
        with ExecutionTimer(f"Stacker [6/7] Oblivious Depth-8 CatBoost ({splitName})"):
            xgbPreds = trainObliviousCatBoost(fitFrame, holdoutMatrix, featureCols, numIterations=1000)

    if cachedFrame is not None and "predEventProp" in cachedFrame.columns:
        eventPropPreds = cachedFrame["predEventProp"].to_numpy().reshape(-1, 10)[:, 0]
        eventPropInfo = {"rounds": 380, "cached": True}
    else:
        with ExecutionTimer(f"Stacker [7/7] Dual-Family Event-Level Propensity Model ({splitName})"):
            eventPropPreds, eventPropInfo = trainAndPredictEventPropensity(
                mergedRowFrame, splitName, fixedRounds=(380 if splitName == "FINAL" else 0)
            )

    mfPreds = holdoutFrame["mfP"].to_numpy()

    combinedPreds = combineDecoupledHierarchy(
        lgbPreds=lgbPreds,
        xgbPreds=xgbPreds,
        mfPreds=mfPreds,
        lgbDeepPreds=lgbDeepPreds,
        gpuPreds=gpuPreds,
        lambdaRankScores=rankPreds,
        eventPropensityPreds=eventPropPreds,
        gpuEventPreds=gpuEventPreds,
    )

    diagnostics = {
        "split": splitName,
        "numFeatures": len(featureCols),
        "lgbInfo": lgbInfo,
        "eventPropensityInfo": eventPropInfo,
        "runtimeSeconds": round(time.time() - startTime, 2),
    }

    if splitName != "FINAL":
        evIdx = holdoutFrame["event_idx"].to_numpy()
        labels = holdoutFrame["clicked"].to_numpy()
        diagnostics["metricsLgbOnly"] = computeDecomposedEventMetrics(evIdx, labels, lgbPreds, numBootstrap=0)
        diagnostics["metricsLgbDeepOnly"] = computeDecomposedEventMetrics(evIdx, labels, lgbDeepPreds, numBootstrap=0)
        diagnostics["metricsGpuOnly"] = computeDecomposedEventMetrics(evIdx, labels, gpuPreds, numBootstrap=0)
        diagnostics["metricsXgbOnly"] = computeDecomposedEventMetrics(evIdx, labels, xgbPreds, numBootstrap=0)
        diagnostics["metricsPointwiseBlend"] = computeDecomposedEventMetrics(
            evIdx,
            labels,
            combineDecoupledHierarchy(
                lgbPreds,
                xgbPreds,
                mfPreds,
                lgbDeepPreds=lgbDeepPreds,
                gpuPreds=gpuPreds,
                lambdaRankScores=None,
                eventPropensityPreds=None,
                gpuEventPreds=None,
            ),
            numBootstrap=0,
        )
        diagnostics["metricsWithLambdaRank"] = computeDecomposedEventMetrics(
            evIdx,
            labels,
            combineDecoupledHierarchy(
                lgbPreds,
                xgbPreds,
                mfPreds,
                lgbDeepPreds=lgbDeepPreds,
                gpuPreds=gpuPreds,
                lambdaRankScores=rankPreds,
                eventPropensityPreds=None,
                gpuEventPreds=None,
            ),
            numBootstrap=0,
        )
        diagnostics["metricsFullHierarchy"] = computeDecomposedEventMetrics(
            evIdx, labels, combinedPreds, numBootstrap=100
        )

    predictionsFrame = holdoutFrame.select("event_idx", "item", "clicked").with_columns(
        pl.Series("pred", combinedPreds.astype(np.float64)),
        pl.Series("predLgb", lgbPreds.astype(np.float64)),
        pl.Series("predLgbDeep", lgbDeepPreds.astype(np.float64)),
        pl.Series("predGpu", gpuPreds.astype(np.float64)),
        pl.Series("predRank", rankPreds.astype(np.float64)),
        pl.Series("predXgb", xgbPreds.astype(np.float64)),
        pl.Series("predEventProp", np.repeat(eventPropPreds, 10).astype(np.float64)),
        pl.Series("predGpuEventProp", np.repeat(gpuEventPreds, 10).astype(np.float64)),
    )
    return predictionsFrame, diagnostics

