"""
Hierarchical Multi-Objective Stacker Controller for mfOofEventLevelBlendV3.
Decouples and jointly optimizes Within-Slate Ranking (withinAuc) and Event-Level Propensity (eventAuc):
  1. Multi-Seed Pointwise Binary LightGBM-31 (calibrated row log-odds).
  2. Multi-Seed Deeper Regularized LightGBM-63 (higher-order feature interaction refinement).
  3. Slate-Grouped Pairwise LambdaRank LightGBM (group=10 pairwise within-slate refinement).
  4. Oblivious Depth-8 CatBoost Classifier (structural GBDT diversity).
  5. Out-of-Fold Softmax MF Direct Probability Anchor (mfP).
  6. Dedicated Dual-Family Event-Level Propensity Model (LightGBM + CatBoost).
  7. Vectorized Choice-Consistent Event Shift Solver (eliminates Jensen's inequality / spiky-slate distortion).
Strictly adheres to zero-underscore naming convention.
"""

import time
from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import polars as pl

from commonConfig import ExecutionTimer, artifactsDirectory, defaultSeed, secondsPerDay
from eventPropensityModel import trainAndPredictEventPropensity
from gpuSlateChoiceModel import trainAndPredictGpuSlateChoiceModel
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
    featureCols: list[str],
    cutoffTimestamp: int,
    fixedRounds: int = 0,
) -> tuple[np.ndarray, dict]:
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
        innerBooster = lgb.train(
            {**lgbParams, "seed": defaultSeed},
            dsInnerTr,
            num_boost_round=3000,
            valid_sets=[dsInnerVal],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        bestInnerIter = int(innerBooster.best_iteration)
        innerEsAuc = float(innerBooster.best_score["valid_0"]["auc"])
        refitRounds = int(round(bestInnerIter * 1.10))

    fitMatrix = fitFrame.select(featureCols).to_numpy().astype(np.float32)
    fitLabels = fitFrame["clicked"].to_numpy()

    seedPreds = []
    for seedOffset in (0, 7):
        dsFit = lgb.Dataset(fitMatrix, fitLabels, feature_name=featureCols, free_raw_data=True)
        booster = lgb.train(
            {**lgbParams, "seed": defaultSeed + seedOffset},
            dsFit,
            num_boost_round=refitRounds,
        )
        seedPreds.append(booster.predict(holdoutMatrix))

    avgLogits = np.mean([safeLogit(p) for p in seedPreds], axis=0)
    return safeSigmoid(avgLogits), {
        "bestInnerIter": bestInnerIter,
        "refitRounds": refitRounds,
        "innerEsAuc": innerEsAuc,
    }


def trainDeepRegularizedLightGbm(
    fitFrame: pl.DataFrame,
    holdoutMatrix: np.ndarray,
    featureCols: list[str],
    numRounds: int = 850,
) -> np.ndarray:
    """
    Trains a deeper, higher-regularization 2-seed LightGBM binary classifier (num_leaves=63,
    colsample=0.45, L1+L2 regularization) to capture higher-order feature interactions.
    """
    deepParams = {
        "objective": "binary",
        "learning_rate": 0.025,
        "num_leaves": 63,
        "min_data_in_leaf": 600,
        "feature_fraction": 0.45,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "reg_alpha": 1.5,
        "lambda_l2": 5.0,
        "verbose": -1,
        "num_threads": 10,
        "metric": "auc",
    }
    fitMatrix = fitFrame.select(featureCols).to_numpy().astype(np.float32)
    fitLabels = fitFrame["clicked"].to_numpy()

    seedPreds = []
    for seedOffset in (1000, 2000):
        dsFit = lgb.Dataset(fitMatrix, fitLabels, feature_name=featureCols, free_raw_data=True)
        booster = lgb.train(
            {**deepParams, "seed": defaultSeed + seedOffset},
            dsFit,
            num_boost_round=numRounds,
        )
        seedPreds.append(booster.predict(holdoutMatrix))

    avgLogits = np.mean([safeLogit(p) for p in seedPreds], axis=0)
    return safeSigmoid(avgLogits)


def trainSlateLambdaRanker(
    fitFrame: pl.DataFrame,
    holdoutMatrix: np.ndarray,
    featureCols: list[str],
    numRounds: int = 600,
) -> np.ndarray:
    """
    Trains a Slate-Grouped Pairwise LambdaRank LightGBM model (group size = 10)
    to specifically sharpen within-slate candidate rankings (withinAuc).
    """
    sortedFit = fitFrame.sort("event_idx", "item")
    numFitEvents = sortedFit.height // 10
    groupSizes = [10] * numFitEvents

    rankParams = {
        "objective": "lambdarank",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 600,
        "feature_fraction": 0.50,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 3.0,
        "ndcg_eval_at": [1, 3, 5],
        "verbose": -1,
        "num_threads": 10,
        "seed": defaultSeed + 100,
    }

    dsRank = lgb.Dataset(
        sortedFit.select(featureCols).to_numpy().astype(np.float32),
        sortedFit["clicked"].to_numpy(),
        group=groupSizes,
        feature_name=featureCols,
        free_raw_data=True,
    )
    booster = lgb.train(rankParams, dsRank, num_boost_round=numRounds)
    return booster.predict(holdoutMatrix)


def trainObliviousCatBoost(
    fitFrame: pl.DataFrame,
    holdoutMatrix: np.ndarray,
    featureCols: list[str],
    numIterations: int = 1000,
) -> np.ndarray:
    """Trains an oblivious-tree depth-8 CatBoost binary classifier on the same feature matrix."""
    fitMatrix = fitFrame.select(featureCols).to_numpy().astype(np.float32)
    fitLabels = fitFrame["clicked"].to_numpy().astype(np.int32)
    classifier = CatBoostClassifier(
        iterations=numIterations,
        learning_rate=0.055,
        depth=8,
        l2_leaf_reg=5.0,
        loss_function="Logloss",
        eval_metric="AUC",
        thread_count=10,
        random_seed=defaultSeed,
        verbose=False,
        border_count=128,
    )
    classifier.fit(fitMatrix, fitLabels)
    return classifier.predict_proba(holdoutMatrix)[:, 1]


def combineDecoupledHierarchy(
    lgbPreds: np.ndarray,
    xgbPreds: np.ndarray,
    mfPreds: np.ndarray,
    lgbDeepPreds: np.ndarray = None,
    gpuPreds: np.ndarray = None,
    lambdaRankScores: np.ndarray = None,
    eventPropensityPreds: np.ndarray = None,
    withinWeightXgb: float = 0.22,
    withinWeightGpu: float = 0.28,
    withinWeightMf: float = 0.03,
    withinWeightLgbDeep: float = 0.20,
    withinWeightLambdaRank: float = 0.02,
    eventWeightPropensitySolver: float = 0.35,
    eventWeightMfChoiceSolver: float = 0.12,
    eventWeightGpuChoiceSolver: float = 0.12,
    targetEventToWithinStdRatio: float = 0.275,
) -> np.ndarray:
    """
    Combines predictions across models by decoupling Within-Slate Logits and Choice-Consistent Event Logits:
      1. Within-Slate Backbone: weighted log-odds across LGB-31, LGB-63, CatBoost-8, GPU Neural Choice Net, and OOF MF.
      2. Choice-Consistent Event Solver: solves sum_{c=1}^{10} sigmoid(w[e,c] + m*[e]) == P_event[e]
         for the Event Propensity Model, Softmax MF Choice Hurdle, and GPU Choice Model.
      3. Variance-Shrinkage Restoration: restores optimal event-to-within std ratio (0.275).
    """
    zLgb = safeLogit(lgbPreds).reshape(-1, 10)
    zXgb = safeLogit(xgbPreds).reshape(-1, 10)
    zMf = safeLogit(mfPreds).reshape(-1, 10)

    if gpuPreds is not None and withinWeightGpu > 0.0:
        zGpu = safeLogit(gpuPreds).reshape(-1, 10)
    else:
        zGpu = zXgb
        withinWeightGpu = 0.0

    if lgbDeepPreds is not None and withinWeightLgbDeep > 0.0:
        zLgbDeep = safeLogit(lgbDeepPreds).reshape(-1, 10)
        withinWeightLgb31 = 1.0 - withinWeightLgbDeep - withinWeightXgb - withinWeightGpu - withinWeightMf
        withinRaw = (
            withinWeightLgb31 * zLgb
            + withinWeightLgbDeep * zLgbDeep
            + withinWeightXgb * zXgb
            + withinWeightGpu * zGpu
            + withinWeightMf * zMf
        )
        mLgbCombined = 0.60 * zLgb.mean(axis=1, keepdims=True) + 0.40 * zLgbDeep.mean(axis=1, keepdims=True)
    else:
        withinWeightLgb31 = 1.0 - withinWeightXgb - withinWeightGpu - withinWeightMf
        withinRaw = (
            withinWeightLgb31 * zLgb
            + withinWeightXgb * zXgb
            + withinWeightGpu * zGpu
            + withinWeightMf * zMf
        )
        mLgbCombined = zLgb.mean(axis=1, keepdims=True)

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

    if eventPropensityPreds is None or (eventWeightPropensitySolver == 0.0 and eventWeightMfChoiceSolver == 0.0):
        pointwiseEventMean = 0.40 * mLgbMatched + 0.20 * mXgbMatched + 0.25 * mGpuMatched + 0.15 * mMfMatched
        return safeSigmoid((withinSlateLogits + pointwiseEventMean).ravel())

    evProbsUnique = (
        eventPropensityPreds.reshape(-1, 10)[:, :1]
        if eventPropensityPreds.size == lgbPreds.size
        else eventPropensityPreds.reshape(-1, 1)
    )
    mEvSolved = stdMatchLogits(
        solveChoiceConsistentEventShift(withinSlateLogits, evProbsUnique),
        referenceEventMean,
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

    remWeight = 1.0 - eventWeightPropensitySolver - eventWeightMfChoiceSolver - eventWeightGpuChoiceSolver
    wEvLgb = 0.45 * remWeight
    wEvXgb = 0.15 * remWeight
    wEvGpu = 0.20 * remWeight
    wEvMf = 0.20 * remWeight

    combinedEventMean = (
        wEvLgb * mLgbMatched
        + wEvXgb * mXgbMatched
        + wEvGpu * mGpuMatched
        + wEvMf * mMfMatched
        + eventWeightPropensitySolver * mEvSolved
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
) -> tuple[pl.DataFrame, dict]:
    """
    Executes the full 6-component Hierarchical Stacker Committee on a split (e.g., VB or FINAL)
    and returns holdout predictions along with decomposed validation metrics.
    """
    startTime = time.time()
    mergedRowFrame = mergedRowFrame.sort("event_idx", "item")
    featureCols = [col for col in mergedRowFrame.columns if col not in excludedColumns]

    fitFrame = mergedRowFrame.filter(pl.col("is_holdout") == 0)
    holdoutFrame = mergedRowFrame.filter(pl.col("is_holdout") == 1).sort("event_idx", "item")
    holdoutMatrix = holdoutFrame.select(featureCols).to_numpy().astype(np.float32)
    cutoffTimestamp = splitCutoffs[splitName]

    cachedPredPath = artifactsDirectory / f"holdoutPred{splitName}.parquet"
    cachedFrame = None
    if reuseCachedModels and cachedPredPath.exists():
        cachedFrame = pl.read_parquet(cachedPredPath).sort("event_idx", "item")
        if cachedFrame.height != holdoutFrame.height:
            cachedFrame = None

    if cachedFrame is not None and "predLgb" in cachedFrame.columns:
        lgbPreds = cachedFrame["predLgb"].to_numpy()
        lgbInfo = {"bestInnerIter": 900, "refitRounds": 990, "cached": True}
    else:
        with ExecutionTimer(f"Stacker [1/6] Pointwise Binary LightGBM-31 ({splitName})"):
            lgbPreds, lgbInfo = trainPointwiseLightGbm(
                fitFrame, holdoutMatrix, featureCols, cutoffTimestamp, fixedRounds=fixedLgbRounds
            )

    if cachedFrame is not None and "predLgbDeep" in cachedFrame.columns:
        lgbDeepPreds = cachedFrame["predLgbDeep"].to_numpy()
    else:
        with ExecutionTimer(f"Stacker [2/6] Deeper Regularized LightGBM-63 ({splitName})"):
            lgbDeepPreds = trainDeepRegularizedLightGbm(
                fitFrame, holdoutMatrix, featureCols, numRounds=850
            )

    if cachedFrame is not None and "predGpu" in cachedFrame.columns:
        gpuPreds = cachedFrame["predGpu"].to_numpy()
    else:
        with ExecutionTimer(f"Stacker [3/6] GPU Slate Choice Neural Network ({splitName})"):
            gpuPreds = trainAndPredictGpuSlateChoiceModel(
                fitFrame, holdoutFrame, featureCols, epochs=3, batchSize=2048
            )

    if cachedFrame is not None and "predRank" in cachedFrame.columns:
        rankPreds = cachedFrame["predRank"].to_numpy()
    else:
        with ExecutionTimer(f"Stacker [4/6] Slate Pairwise LambdaRank LightGBM ({splitName})"):
            rankPreds = trainSlateLambdaRanker(
                fitFrame, holdoutMatrix, featureCols, numRounds=600
            )

    if cachedFrame is not None and "predXgb" in cachedFrame.columns:
        xgbPreds = cachedFrame["predXgb"].to_numpy()
    else:
        with ExecutionTimer(f"Stacker [5/6] Oblivious Depth-8 CatBoost ({splitName})"):
            xgbPreds = trainObliviousCatBoost(fitFrame, holdoutMatrix, featureCols, numIterations=1000)

    if cachedFrame is not None and "predEventProp" in cachedFrame.columns:
        eventPropPreds = cachedFrame["predEventProp"].to_numpy().reshape(-1, 10)[:, 0]
        eventPropInfo = {"rounds": 380, "cached": True}
    else:
        with ExecutionTimer(f"Stacker [6/6] Dual-Family Event-Level Propensity Model ({splitName})"):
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
    )
    return predictionsFrame, diagnostics

