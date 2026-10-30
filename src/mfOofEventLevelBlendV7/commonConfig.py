"""
Shared configuration, paths, timing utilities, and fast in-memory dataset reconstruction
for mfOofEventLevelBlendV7. Strictly adheres to zero-underscore naming convention.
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
referencesDirectory = packageRoot / "data" / "references"

sourceInterimDirectory = projectRoot / "src" / "mfOofEventLevelBlend_0.827426" / "data" / "interim"
rawDataDirectory = projectRoot / "data"
championV6SubmissionPath = projectRoot / "src" / "mfOofEventLevelBlendV6" / "submission.csv"
champion468SubmissionPath = projectRoot / "src" / "mfOofEventLevelBlend_0.827468" / "submission.csv"
baseChampionSubmissionPath = projectRoot / "src" / "mfOofEventLevelBlend_0.827426" / "submission.csv"
peakReferenceSubmissionPath = referencesDirectory / "peakReferenceSubmission.csv"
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


def reconstructEncodedTables(arraysBundle: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Reconstructs polars eventsFrame and candidatesFrame from dense in-memory numpy arrays.
    Preserves exact types and schema expected by downstream feature pipelines.
    """
    numEvents = len(arraysBundle["ts"])

    historyItemsList = []
    historyTimestampsList = []
    denseHist = arraysBundle["hist"]
    denseAge = arraysBundle["hage"]
    eventTimestamps = arraysBundle["ts"]

    for i in range(numEvents):
        validMask = denseHist[i] != -1
        historyItemsList.append(denseHist[i][validMask].tolist())
        historyTimestampsList.append((eventTimestamps[i] - denseAge[i][validMask]).tolist())

    eventsFrame = pl.DataFrame({
        "event_idx": arraysBundle["event_idx"],
        "user": arraysBundle["user"],
        "ts": arraysBundle["ts"],
        "is_eval": arraysBundle["is_eval"],
        "hist_items": historyItemsList,
        "hist_ts": historyTimestampsList,
    })

    repeatedEventIdx = np.repeat(arraysBundle["event_idx"], 10)
    flatItems = arraysBundle["items"].ravel()
    flatClicked = arraysBundle["clicked"].ravel()

    candidatesFrame = pl.DataFrame({
        "event_idx": repeatedEventIdx,
        "item": flatItems,
        "clicked": flatClicked,
    })

    return eventsFrame, candidatesFrame
