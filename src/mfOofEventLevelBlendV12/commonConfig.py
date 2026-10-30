"""
Shared configuration, paths, timing utilities, and fast in-memory dataset reconstruction
for mfOofEventLevelBlendV3. Strictly adheres to zero-underscore naming convention.
"""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

projectRoot = Path(__file__).resolve().parents[2]
packageRoot = Path(__file__).resolve().parent
artifactsDirectory = packageRoot / "artifacts"
featuresDirectory = packageRoot / "data" / "features"

sourceInterimDirectory = projectRoot / "src" / "mfOofEventLevelBlend_0.827426" / "data" / "interim"
rawDataDirectory = projectRoot / "data"
championV11SubmissionPath = projectRoot / "src" / "mfOofEventLevelBlendV11" / "submission.csv"
championV9SubmissionPath = projectRoot / "src" / "mfOofEventLevelBlendV9" / "submission.csv"
championV7SubmissionPath = projectRoot / "src" / "mfOofEventLevelBlendV7" / "submission.csv"
champion468SubmissionPath = projectRoot / "src" / "mfOofEventLevelBlend_0.827468" / "submission.csv"
baseChampionSubmissionPath = projectRoot / "src" / "mfOofEventLevelBlend_0.827426" / "submission.csv"
nonlinearEnsembleDirectory = projectRoot / "src" / "MFNonlinearHeadEnsemble_0.826145"

defaultSeed = 42
secondsPerDay = 86400
trainStartTimestamp = 1737331200
officialCutoffTimestamp = 1737936000
expectedEvalRows = 529390


class ExecutionTimer:
    """Context manager for logging stage execution duration."""

    def __init__(self, stageLabel: str):
        self.stageLabel = stageLabel
        self.startTime = 0.0
        self.elapsedSeconds = 0.0

    def __enter__(self):
        self.startTime = time.time()
        return self

    def __exit__(self, *unusedArgs):
        self.elapsedSeconds = time.time() - self.startTime
        print(f"[{self.stageLabel}] {self.elapsedSeconds:.2f}s", flush=True)


def saveJsonReport(reportObject: dict, targetPath: Path) -> None:
    """Writes a dictionary report to disk as formatted JSON."""
    targetPath.parent.mkdir(parents=True, exist_ok=True)
    targetPath.write_text(json.dumps(reportObject, indent=2, default=str))


def loadArraysBundle() -> dict:
    """Loads the pre-encoded dense event/candidate arrays from interim storage."""
    arraysPath = sourceInterimDirectory / "arrays.npz"
    if not arraysPath.exists():
        raise FileNotFoundError(f"Required encoded arrays missing at: {arraysPath}")
    return dict(np.load(arraysPath))


def reconstructEncodedTables(arraysBundle: dict = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Reconstructs the encoded events and candidates Polars DataFrames in-memory from arrays.npz
    in under 0.6 seconds without re-streaming the 6.8 GB raw CSV.
    """
    if arraysBundle is None:
        arraysBundle = loadArraysBundle()

    numItems = int(arraysBundle["n_items"])
    histMatrix = arraysBundle["hist"]
    hageMatrix = arraysBundle["hage"]
    timestamps = arraysBundle["ts"]
    eventIndices = arraysBundle["event_idx"]

    validMask = histMatrix < numItems
    historyLengths = validMask.sum(axis=1)

    flatEventIdx = np.repeat(eventIndices, historyLengths)
    flatHistItems = histMatrix[validMask].astype(np.int32)
    flatHistTs = (
        np.repeat(timestamps, historyLengths)
        - np.round(hageMatrix[validMask].astype(np.float64) * float(secondsPerDay) / 60.0).astype(np.int64) * 60
    )

    historyFrame = (
        pl.DataFrame({
            "event_idx": flatEventIdx,
            "hist_items": flatHistItems,
            "hist_ts": flatHistTs,
        })
        .group_by("event_idx", maintain_order=True)
        .agg(pl.col("hist_items"), pl.col("hist_ts"))
    )

    eventsFrame = (
        pl.DataFrame({
            "event_idx": eventIndices,
            "user": arraysBundle["user"],
            "ts": timestamps,
            "is_eval": arraysBundle["is_eval"],
        })
        .join(historyFrame, on="event_idx", how="left")
        .with_columns(
            pl.col("hist_items").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
            pl.col("hist_ts").fill_null(pl.lit([], dtype=pl.List(pl.Int64))),
        )
        .sort("event_idx")
    )

    rawClicked = arraysBundle["clicked"].ravel()
    candidatesFrame = (
        pl.DataFrame({
            "event_idx": np.repeat(eventIndices, 10).astype(np.int32),
            "item": arraysBundle["items"].ravel().astype(np.int32),
            "clicked": np.where(rawClicked < 0, 0, rawClicked).astype(np.int8),
        })
        .with_columns(
            pl.when(pl.col("event_idx") >= 686824)
            .then(None)
            .otherwise(pl.col("clicked"))
            .alias("clicked")
        )
    )

    return eventsFrame, candidatesFrame

