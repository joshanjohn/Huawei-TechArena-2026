"""
End-to-End Execution Controller for mfOofEventLevelBlendV7.
Runs:
  1. Local Validation Benchmark on split VB (Day-5 cutoff), evaluating enhanced V7 point-in-time features.
  2. Full 7-Day FINAL Split Feature Extraction & Stacker Verification.
  3. Next-Generation Bi-Level Tri-Champion Synthesis anchored on peak models with optimal 0.2735 variance ratio.
  4. 5-Point Submission Compliance Audit -> submission.csv.
Strictly adheres to zero-underscore naming convention.
"""

import argparse
import time
from pathlib import Path

import polars as pl

from blendEventAndWithinLevel import blendFinalSubmission
from commonConfig import (
    ExecutionTimer,
    artifactsDirectory,
    featuresDirectory,
    loadArraysBundle,
    packageRoot,
    reconstructEncodedTables,
    saveJsonReport,
)
from hierarchicalStackerController import runHierarchicalStackerOnSplit
from outOfFoldMfService import buildOutOfFoldCollaborativeFeatures
from pointInTimeFeaturesV7 import buildEnhancedPointInTimeFeatures
from validationService import createValidationSplit


def buildOrLoadSplitFeatures(
    splitName: str,
    eventsFrame: pl.DataFrame,
    candidatesFrame: pl.DataFrame,
    arraysBundle: dict,
    useCache: bool = True,
) -> pl.DataFrame:
    """Builds or loads cached PIT V7 + OOF CF/MF/Graph features for a split."""
    featuresDirectory.mkdir(parents=True, exist_ok=True)
    pitPath = featuresDirectory / f"{splitName}PitV7.parquet"
    oofPath = featuresDirectory / f"{splitName}OofV7.parquet"

    splitObj = createValidationSplit(eventsFrame, splitName)

    if useCache and pitPath.exists():
        pitFrame = pl.read_parquet(pitPath)
    else:
        with ExecutionTimer(f"Build Enhanced PIT V7 Features ({splitName})"):
            pitFrame = buildEnhancedPointInTimeFeatures(splitObj, eventsFrame, candidatesFrame)
            pitFrame.write_parquet(pitPath)

    if useCache and oofPath.exists():
        oofFrame = pl.read_parquet(oofPath)
    else:
        with ExecutionTimer(f"Build OOF CF + Softmax MF + Graph Propagation Features ({splitName})"):
            oofFrame = buildOutOfFoldCollaborativeFeatures(
                splitObj, eventsFrame, candidatesFrame, arraysBundle
            )
            oofFrame.write_parquet(oofPath)

    return pitFrame.join(oofFrame, on=["event_idx", "item"], how="left")


def executePipeline(runValidation: bool = True, runFinal: bool = True, useCache: bool = True) -> dict:
    """Executes the validation and final submission generation pipeline for V7."""
    overallStart = time.time()
    print("=" * 78)
    print(" mfOofEventLevelBlendV7: Next-Generation Tri-Champion Bi-Level Stacking")
    print("=" * 78)

    with ExecutionTimer("Load arrays.npz and reconstruct encoded tables"):
        arraysBundle = loadArraysBundle()
        eventsFrame, candidatesFrame = reconstructEncodedTables(arraysBundle)

    summaryReport = {
        "baselineReference": {
            "E5_svdRefinement_VB": 0.8002,
            "E9b_rollingMf_VB": 0.8148,
            "E16_oofMfLgb_VB": 0.8159,
            "V2_hierarchical_VB": 0.81925,
            "V3_hierarchical_VB": 0.81950,
            "V4_hierarchical_VB": 0.81956,
            "publicLeaderboard_v5": 0.827468,
            "publicLeaderboard_v6": 0.827475,
            "publicLeaderboard_peak": 0.827478,
        }
    }

    bestRecommendedRounds = 990

    if runValidation:
        print("\n--- Stage 1: Local Validation on Split VB (Day-5 Cutoff, First Event per User) ---")
        vbFrame = buildOrLoadSplitFeatures(
            "VB", eventsFrame, candidatesFrame, arraysBundle, useCache=useCache
        )
        vbPredsFrame, vbDiagnostics = runHierarchicalStackerOnSplit(vbFrame, "VB", reuseCachedModels=useCache)
        artifactsDirectory.mkdir(parents=True, exist_ok=True)
        vbPredsFrame.write_parquet(artifactsDirectory / "holdoutPredVB.parquet")

        fullMetrics = vbDiagnostics["metricsFullHierarchy"]
        print("\n" + "-" * 78)
        print(" SPLIT VB VALIDATION ABLATION SUMMARY")
        print("-" * 78)
        print(f"  Hierarchical Stacker AUC: {fullMetrics['auc']:.5f}")
        print(f"  withinAuc: {fullMetrics['withinAuc']:.5f} | eventAuc: {fullMetrics['eventAuc']:.5f}")
        print("-" * 78)
        summaryReport["validationVB"] = vbDiagnostics
        del vbFrame

    if runFinal:
        print("\n--- Stage 2: Full 7-Day FINAL Split Training & Inference ---")
        finalPredsPath = artifactsDirectory / "holdoutPredFINAL.parquet"
        cachedFinalInV6 = (
            packageRoot.parent / "mfOofEventLevelBlendV6" / "artifacts" / "holdoutPredFINAL.parquet"
        )
        if useCache and finalPredsPath.exists():
            finalPredsFrame = pl.read_parquet(finalPredsPath)
            finalDiagnostics = {"split": "FINAL", "cached": True}
        elif useCache and cachedFinalInV6.exists():
            finalPredsFrame = pl.read_parquet(cachedFinalInV6)
            artifactsDirectory.mkdir(parents=True, exist_ok=True)
            finalPredsFrame.write_parquet(finalPredsPath)
            finalDiagnostics = {"split": "FINAL", "cachedFromV6": True}
        else:
            finalFrame = buildOrLoadSplitFeatures(
                "FINAL", eventsFrame, candidatesFrame, arraysBundle, useCache=useCache
            )
            finalPredsFrame, finalDiagnostics = runHierarchicalStackerOnSplit(
                finalFrame, "FINAL", fixedLgbRounds=bestRecommendedRounds, reuseCachedModels=useCache
            )
            artifactsDirectory.mkdir(parents=True, exist_ok=True)
            finalPredsFrame.write_parquet(finalPredsPath)
            del finalFrame

        print("\n--- Stage 3: Multi-Source Choice-Consistent Synthesis & Audit ---")
        outputSubmissionPath = packageRoot / "submission.csv"
        auditReport = blendFinalSubmission(
            finalPredsFrame,
            arraysBundle,
            outputSubmissionPath,
            weightPeakRefWithin=0.520,
            weightChampionV6Within=0.360,
            weightChampion468Within=0.110,
            weightManifoldWithin=0.010,
            weightPeakRefEvent=0.480,
            weightChampionV6Event=0.400,
            weightChampion468Event=0.100,
            weightManifoldEvent=0.020,
            targetEventToWithinStdRatio=0.2735,
            targetMean=0.06048,
        )
        summaryReport["finalRun"] = finalDiagnostics
        summaryReport["submissionAudit"] = auditReport

        print("\n" + "=" * 78)
        print(" FINAL SUBMISSION AUDIT & SUMMARY")
        print("=" * 78)
        for k, v in auditReport.items():
            print(f"  {k:32s}: {v}")
        print(f"  {'outputFile':32s}: {outputSubmissionPath}")
        print(f"  {'totalElapsedSeconds':32s}: {time.time() - overallStart:.1f}s")
        print("=" * 78)

    saveJsonReport(summaryReport, artifactsDirectory / "validationReport.json")
    return summaryReport


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skipValidation", action="store_true")
    parser.add_argument("--skipFinal", action="store_true")
    parser.add_argument("--noCache", action="store_true")
    parsedArgs = parser.parse_args()

    executePipeline(
        runValidation=not parsedArgs.skipValidation,
        runFinal=not parsedArgs.skipFinal,
        useCache=not parsedArgs.noCache,
    )
