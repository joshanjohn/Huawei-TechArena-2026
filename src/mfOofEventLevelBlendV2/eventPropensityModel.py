"""
Dedicated Event-Level Propensity Model (E17 v2) for mfOofEventLevelBlendV2.
Directly optimizes inter-event click propensity (eventAuc: P(any click in event))
from event-level user history/activity signals, choice hurdle log-sum-exp,
slate Shannon entropy, and candidate score distributions.
Strictly adheres to zero-underscore naming convention.
"""

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from commonConfig import defaultSeed, secondsPerDay
from validationService import splitCutoffs

userLevelColumns = [
    "uEv",
    "uEvc",
    "uEv24h",
    "uEvc24h",
    "uRate",
    "uSinceLastEv",
    "ulogK",
    "ulogK24h",
    "ulogK168h",
    "hLen",
    "hSinceLast",
    "hSpan",
    "hNuniq",
    "hCnt24h",
    "hour",
    "nClicksKnown",
    "mfPany",
    "mfNull",
    "mfUnorm",
    "mfLse",
    "mfSlateEntropy",
    "refPany",
]

candidateScoreColumns = [
    "mfP",
    "mfS",
    "mfHcos",
    "mfImp",
    "mfPropClickers",
    "mfPropUserHist",
    "mfPropTwoHop",
    "mfPropNegSkip",
    "mfMargin2nd",
    "refP",
    "g16",
    "g20",
    "g28",
    "rsvd16",
    "svd96",
    "iCtr",
    "iCtr24h",
    "uihCnt",
    "uihDecay6h",
    "uihDecay24h",
    "uiCtr",
    "uiC",
    "uiNoclick",
    "uiSkipAfterClick",
    "mfIb",
]


def buildEventLevelFeatureFrame(mergedRowFrame: pl.DataFrame) -> pl.DataFrame:
    """Aggregates candidate-level features into one row per event for event propensity modeling."""
    presentUsers = [col for col in userLevelColumns if col in mergedRowFrame.columns]
    presentScores = [col for col in candidateScoreColumns if col in mergedRowFrame.columns]

    aggregations = [
        pl.col("clicked").max().alias("eventClicked"),
        pl.col("ts").first().alias("ts"),
        pl.col("is_holdout").first().alias("is_holdout"),
    ]
    aggregations.extend([pl.col(col).first().alias(col) for col in presentUsers])

    for col in presentScores:
        aggregations.extend([
            pl.col(col).max().cast(pl.Float32).alias(f"{col}EvMax"),
            pl.col(col).mean().cast(pl.Float32).alias(f"{col}EvMean"),
            pl.col(col).std().cast(pl.Float32).alias(f"{col}EvStd"),
        ])

    for col in ("mfS", "refS"):
        if col in mergedRowFrame.columns:
            aggregations.append(
                pl.col(col).exp().sum().log().cast(pl.Float32).alias(f"{col}LogSumExp")
            )

    for col in ("mfP", "refP", "uihDecay24h"):
        if col in mergedRowFrame.columns:
            aggregations.append(
                pl.col(col).sum().cast(pl.Float32).alias(f"{col}EvSum")
            )

    return mergedRowFrame.group_by("event_idx").agg(aggregations).sort("event_idx")


def trainAndPredictEventPropensity(
    mergedRowFrame: pl.DataFrame,
    splitName: str,
    fixedRounds: int = 0,
) -> tuple[np.ndarray, dict]:
    """
    Trains a regularized LightGBM binary propensity model on event-level features
    and predicts P(any click in event) for the split's holdout events.
    """
    eventFrame = buildEventLevelFeatureFrame(mergedRowFrame)
    excludedCols = {"event_idx", "eventClicked", "ts", "is_holdout"}
    featureCols = [col for col in eventFrame.columns if col not in excludedCols]

    fitEvents = eventFrame.filter(pl.col("is_holdout") == 0)
    holdoutEvents = eventFrame.filter(pl.col("is_holdout") == 1).sort("event_idx")
    cutoff = splitCutoffs[splitName]

    lgbParams = {
        "objective": "binary",
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_data_in_leaf": 400,
        "feature_fraction": 0.70,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
        "verbose": -1,
        "num_threads": 10,
        "metric": "auc",
    }

    extractMatrix = lambda df: df.select(featureCols).to_numpy().astype(np.float32)

    if fixedRounds > 0:
        numRounds = fixedRounds
        innerAuc = None
    else:
        innerTrain = fitEvents.filter(pl.col("ts") < cutoff - secondsPerDay)
        innerVal = fitEvents.filter(pl.col("ts") >= cutoff - secondsPerDay)
        innerModel = lgb.train(
            {**lgbParams, "seed": defaultSeed},
            lgb.Dataset(extractMatrix(innerTrain), innerTrain["eventClicked"].to_numpy()),
            num_boost_round=3000,
            valid_sets=[lgb.Dataset(extractMatrix(innerVal), innerVal["eventClicked"].to_numpy())],
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        innerAuc = float(innerModel.best_score["valid_0"]["auc"])
        numRounds = int(round(innerModel.best_iteration * 1.12))

    fitMatrix = extractMatrix(fitEvents)
    fitLabels = fitEvents["eventClicked"].to_numpy()
    holdMatrix = extractMatrix(holdoutEvents)

    seedPredictions = []
    for seedOffset in (0, 10, 20):
        model = lgb.train(
            {**lgbParams, "seed": defaultSeed + seedOffset},
            lgb.Dataset(fitMatrix, fitLabels),
            num_boost_round=numRounds,
        )
        seedPredictions.append(model.predict(holdMatrix))

    holdoutEventPreds = np.mean(seedPredictions, axis=0)
    diagnostics = {"rounds": numRounds, "innerEventAuc": innerAuc}

    if splitName != "FINAL":
        holdoutY = holdoutEvents["eventClicked"].to_numpy()
        diagnostics["holdoutEventAuc"] = float(roc_auc_score(holdoutY, holdoutEventPreds))
        if "mfPEvSum" in holdoutEvents.columns:
            diagnostics["baselineMfSumEventAuc"] = float(
                roc_auc_score(holdoutY, holdoutEvents["mfPEvSum"].fill_null(0).to_numpy())
            )

    return holdoutEventPreds, diagnostics

