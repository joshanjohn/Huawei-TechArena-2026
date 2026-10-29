"""
Time-based validation split construction and decomposed ROC AUC metrics
(Global AUC, Event-Level Propensity AUC, Within-Slate Ranking AUC).
Strictly adheres to zero-underscore naming convention.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from commonConfig import officialCutoffTimestamp, secondsPerDay, trainStartTimestamp

splitCutoffs = {
    "VA": trainStartTimestamp + 4 * secondsPerDay,
    "VB": trainStartTimestamp + 5 * secondsPerDay,
    "VC": trainStartTimestamp + 6 * secondsPerDay,
    "FINAL": officialCutoffTimestamp,
}


@dataclass
class ValidationSplit:
    """Encapsulates point-in-time fit events and first-event-per-user holdout events."""

    splitName: str
    cutoffTimestamp: int
    fitEvents: pl.Series
    holdoutEvents: pl.Series


def createValidationSplit(
    eventsFrame: pl.DataFrame,
    splitName: str,
    burnInDays: int = 1,
) -> ValidationSplit:
    """
    Constructs a chronological split mirroring the official evaluation setup:
    fit rows are strictly before cutoffTimestamp; holdout rows are the first event per user at or after cutoffTimestamp.
    """
    cutoff = splitCutoffs[splitName]
    trainEvents = eventsFrame.filter(~pl.col("is_eval"))
    fitSeries = trainEvents.filter(
        (pl.col("ts") >= trainStartTimestamp + burnInDays * secondsPerDay)
        & (pl.col("ts") < cutoff)
    )["event_idx"]

    if splitName == "FINAL":
        holdoutSeries = eventsFrame.filter(pl.col("is_eval"))["event_idx"]
    else:
        holdoutSeries = (
            trainEvents.filter(pl.col("ts") >= cutoff)
            .sort("ts", "event_idx")
            .group_by("user", maintain_order=True)
            .first()["event_idx"]
        )
    return ValidationSplit(splitName, cutoff, fitSeries, holdoutSeries)


def computeDecomposedEventMetrics(
    eventIndices: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    numBootstrap: int = 100,
    randomSeed: int = 0,
) -> dict:
    """
    Computes Global ROC AUC, Event-Level AUC (any click vs summed probability),
    and Within-Event Slate AUC (share of event negatives ranked below the clicked item).
    """
    frame = pl.DataFrame({
        "e": eventIndices,
        "y": labels.astype(np.int8),
        "p": predictions.astype(np.float64),
    })
    metrics = {"auc": float(roc_auc_score(labels, predictions))}

    eventGrouped = frame.group_by("e").agg(
        pl.col("y").max().alias("y"),
        pl.col("p").sum().alias("s"),
    )
    metrics["eventAuc"] = float(roc_auc_score(eventGrouped["y"], eventGrouped["s"]))

    positiveRows = frame.filter(pl.col("y") == 1).select("e", pl.col("p").alias("pp"))
    withinComparison = (
        frame.filter(pl.col("y") == 0)
        .join(positiveRows, on="e")
        .group_by("e")
        .agg(
            (
                (pl.col("p") < pl.col("pp")).cast(pl.Float64)
                + 0.5 * (pl.col("p") == pl.col("pp")).cast(pl.Float64)
            )
            .mean()
            .alias("a")
        )
    )
    metrics["withinAuc"] = float(withinComparison["a"].mean())

    if numBootstrap > 0:
        sortedFrame = frame.sort("e")
        labelMatrix = sortedFrame["y"].to_numpy().reshape(-1, 10)
        predMatrix = sortedFrame["p"].to_numpy().reshape(-1, 10)
        rng = np.random.default_rng(randomSeed)
        bootSamples = []
        for _ in range(numBootstrap):
            picked = rng.integers(0, len(labelMatrix), len(labelMatrix))
            bootSamples.append(roc_auc_score(labelMatrix[picked].ravel(), predMatrix[picked].ravel()))
        metrics["aucCi95"] = [
            float(np.percentile(bootSamples, 2.5)),
            float(np.percentile(bootSamples, 97.5)),
        ]
    return metrics

