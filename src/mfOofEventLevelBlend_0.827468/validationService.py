"""
Chronological split service and decomposed ROC AUC metrics computation
for mfOofEventLevelBlendV3. Strictly adheres to zero-underscore naming convention.
"""

from dataclasses import dataclass
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from commonConfig import defaultSeed, secondsPerDay

splitCutoffs = {
    "VA": 1737676800,  # Day-4 cutoff (end of day 4)
    "VB": 1737763200,  # Day-5 cutoff (end of day 5, mirrors official evaluation)
    "VC": 1737849600,  # Day-6 cutoff (end of day 6)
    "FINAL": 1737936000,  # Day-7 cutoff (official evaluation cutoff)
}


@dataclass(frozen=True)
class ChronologicalSplit:
    """Represents a validated chronological partition."""

    name: str
    cutoffTimestamp: int
    fitEventIndices: np.ndarray
    holdoutEventIndices: np.ndarray


ValidationSplit = ChronologicalSplit


def createValidationSplit(eventsFrame: pl.DataFrame, splitName: str) -> ChronologicalSplit:
    """
    Constructs a leakage-free chronological validation split.
    For VB, takes each user's first event after the cutoff timestamp, perfectly mirroring
    the official evaluation protocol.
    """
    cutoff = splitCutoffs[splitName]

    if splitName == "FINAL":
        fitEvents = eventsFrame.filter((pl.col("ts") < cutoff) & (pl.col("is_eval") == 0))
        holdoutEvents = eventsFrame.filter(pl.col("is_eval") == 1)
    else:
        postCutoff = eventsFrame.filter(
            (pl.col("ts") >= cutoff) & (pl.col("ts") < cutoff + secondsPerDay) & (pl.col("is_eval") == 0)
        )
        firstPerUser = (
            postCutoff.sort("ts", "event_idx")
            .group_by("user", maintain_order=True)
            .first()
        )
        holdoutIndices = set(firstPerUser["event_idx"].to_list())
        fitEvents = eventsFrame.filter(
            (pl.col("ts") < cutoff) & (~pl.col("event_idx").is_in(holdoutIndices)) & (pl.col("is_eval") == 0)
        )
        holdoutEvents = eventsFrame.filter(pl.col("event_idx").is_in(holdoutIndices))

    return ChronologicalSplit(
        name=splitName,
        cutoffTimestamp=cutoff,
        fitEventIndices=fitEvents["event_idx"].to_numpy().astype(np.int32),
        holdoutEventIndices=holdoutEvents["event_idx"].to_numpy().astype(np.int32),
    )


def computeDecomposedEventMetrics(
    eventIndices: np.ndarray,
    clickedLabels: np.ndarray,
    predictedScores: np.ndarray,
    numBootstrap: int = 0,
) -> dict:
    """
    Computes Global ROC AUC along with its orthogonal decomposition:
      - withinAuc: Within-slate ranking discrimination (intra-event candidate ranking).
      - eventAuc: Slate-level propensity discrimination (inter-event click likelihood).
    Optionally computes 95% bootstrap confidence intervals for Global ROC AUC.
    """
    globalAuc = float(roc_auc_score(clickedLabels, predictedScores))

    evalFrame = pl.DataFrame({
        "event_idx": eventIndices,
        "clicked": clickedLabels,
        "pred": predictedScores,
    })

    slateMetrics = (
        evalFrame.group_by("event_idx")
        .agg(
            pl.col("clicked").sum().alias("numClicks"),
            pl.col("clicked").count().alias("slateSize"),
            pl.col("pred").sum().alias("slatePredSum"),
        )
    )

    eventLabels = (slateMetrics["numClicks"] > 0).cast(pl.Int32).to_numpy()
    eventPredSums = slateMetrics["slatePredSum"].to_numpy()
    eventAuc = (
        float(roc_auc_score(eventLabels, eventPredSums))
        if len(np.unique(eventLabels)) > 1
        else 0.5
    )

    validWithinSlates = slateMetrics.filter(
        (pl.col("numClicks") > 0) & (pl.col("numClicks") < pl.col("slateSize"))
    )

    withinScores = []
    if validWithinSlates.height > 0:
        targetEventIds = set(validWithinSlates["event_idx"].to_list())
        slatesToEval = evalFrame.filter(pl.col("event_idx").is_in(targetEventIds))
        for group in slatesToEval.partition_by("event_idx", as_dict=False):
            yTrue = group["clicked"].to_numpy()
            yScore = group["pred"].to_numpy()
            if len(np.unique(yTrue)) > 1:
                withinScores.append(roc_auc_score(yTrue, yScore))

    withinAuc = float(np.mean(withinScores)) if withinScores else 0.5

    results = {
        "auc": globalAuc,
        "eventAuc": eventAuc,
        "withinAuc": withinAuc,
        "numEvents": int(slateMetrics.height),
    }

    if numBootstrap > 0:
        rng = np.random.default_rng(defaultSeed)
        uniqueEvents = slateMetrics["event_idx"].to_numpy()
        bootAucs = []
        for _ in range(numBootstrap):
            sampleEvents = set(rng.choice(uniqueEvents, size=len(uniqueEvents), replace=True))
            bootMask = np.isin(eventIndices, list(sampleEvents))
            if len(np.unique(clickedLabels[bootMask])) > 1:
                bootAucs.append(roc_auc_score(clickedLabels[bootMask], predictedScores[bootMask]))
        if bootAucs:
            results["aucCi95"] = [
                float(np.percentile(bootAucs, 2.5)),
                float(np.percentile(bootAucs, 97.5)),
            ]

    return results
