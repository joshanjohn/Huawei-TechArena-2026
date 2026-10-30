"""
Dedicated Dual-Family Event-Level Propensity Model (LightGBM + CatBoost) for mfOofEventLevelBlendV3.
Directly optimizes inter-event click propensity (eventAuc: P(any click in event))
from event-level user history/activity signals, choice hurdle log-sum-exp,
slate Shannon entropy, and candidate score distributions.
Strictly adheres to zero-underscore naming convention.
"""

from catboost import CatBoostClassifier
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
    "uClickMomentum",
    "uSessionPos",
    "uSincePrevEvent",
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
    "uihDecay1h",
    "uihDecay6h",
    "uihDecay24h",
    "uihDecay72h",
    "uihDecay168h",
    "uiBurstRatio",
    "uiCtr",
    "uiC",
    "uiNoclick",
    "uiSkipAfterClick",
    "uiCumSkipRate",
    "uiNetPreference",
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

    for col in ("mfP", "refP", "uihDecay1h", "uihDecay6h", "uihDecay24h", "uihDecay168h"):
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
    Trains a regularized dual-family (LightGBM + CatBoost) binary propensity model on event-level
    features and predicts P(any click in event) for the split's holdout events.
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
        "feature_fraction": 0.65,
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

    lgbEventPreds = np.mean(seedPredictions, axis=0)

    catBoostRounds = 750 if splitName == "FINAL" else 650
    catBoostModel = CatBoostClassifier(
        iterations=catBoostRounds,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=8.0,
        loss_function="Logloss",
        thread_count=10,
        random_seed=defaultSeed,
        verbose=False,
    )
    catBoostModel.fit(fitMatrix, fitLabels.astype(np.int32))
    cbEventPreds = catBoostModel.predict_proba(holdMatrix)[:, 1]

    clp = lambda p: np.clip(p, 1e-6, 1.0 - 1e-6)
    blendedLogits = 0.68 * np.log(clp(lgbEventPreds) / (1.0 - clp(lgbEventPreds))) + 0.32 * np.log(clp(cbEventPreds) / (1.0 - clp(cbEventPreds)))
    holdoutEventPreds = 1.0 / (1.0 + np.exp(-blendedLogits))

    diagnostics = {
        "rounds": numRounds,
        "innerEventAuc": innerAuc,
        "numEventFeatures": len(featureCols),
    }

    if splitName != "FINAL":
        holdoutY = holdoutEvents["eventClicked"].to_numpy()
        diagnostics["holdoutEventAuc"] = float(roc_auc_score(holdoutY, holdoutEventPreds))
        diagnostics["lgbOnlyEventAuc"] = float(roc_auc_score(holdoutY, lgbEventPreds))
        diagnostics["cbOnlyEventAuc"] = float(roc_auc_score(holdoutY, cbEventPreds))

    return holdoutEventPreds, diagnostics

