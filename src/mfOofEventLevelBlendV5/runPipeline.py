"""
End-to-End Execution Controller for mfOofEventLevelBlendV5.
Runs:
  1. Local Validation Benchmark on split VB (first event per user after Day-5 cutoff),
     comparing against mfOofEventLevelBlend_0.827426 baselines (E5: 0.8002, E9b: 0.8148, E16: 0.8159, V2: 0.81925, V3: 0.81950, V4: 0.81956).
  2. Full 7-Day FINAL Feature Extraction (Enhanced PIT + 5-Fold OOF Softmax MF + Bipartite Graph Propagation).
  3. Dual-Layer GPU Slate Transformer & GPU Propensity Network Training on Apple Silicon MPS.
  4. Hierarchical 7-Learner Stacker Committee (Transformer + LGB-31 + LGB-63 + CatBoost-8 + LambdaRank + Softmax MF + Propensity Models).
  5. Multi-Source Choice-Consistent Synthesis with Subtle Intra-Slate Candidate Enhancement & 5-Point Compliance Audit -> submission.csv.
Strictly adheres to zero-underscore naming convention.
"""

import argparse
import time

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
from pointInTimeFeatures import buildEnhancedPointInTimeFeatures
from validationService import createValidationSplit


def buildOrLoadSplitFeatures(
    splitName: str,
    eventsFrame: pl.DataFrame,
    candidatesFrame: pl.DataFrame,
    arraysBundle: dict,
    useCache: bool = True,
) -> pl.DataFrame:
    """Builds or loads cached PIT + OOF CF/MF/Graph features for a split."""
    featuresDirectory.mkdir(parents=True, exist_ok=True)
    pitPath = featuresDirectory / f"{splitName}PitV5.parquet"
    oofPath = featuresDirectory / f"{splitName}OofV5.parquet"

    splitObj = createValidationSplit(eventsFrame, splitName)

    if useCache and pitPath.exists():
        pitFrame = pl.read_parquet(pitPath)
    else:
        with ExecutionTimer(f"Build Enhanced PIT Features ({splitName})"):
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
    """Executes the full validation and final submission generation pipeline."""
    overallStart = time.time()
    print("=" * 78)
    print(" mfOofEventLevelBlendV5: Dual GPU Transformer + Multi-Source Candidate Fusion")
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
            "publicLeaderboard_v9": 0.826145,
            "publicLeaderboard_triBase": 0.826192,
            "publicLeaderboard_mfOofEventLevelBlend": 0.827426,
            "publicLeaderboard_v3": 0.827434,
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
        lgbMetrics = vbDiagnostics["metricsLgbOnly"]
        deepMetrics = vbDiagnostics["metricsLgbDeepOnly"]
        gpuMetrics = vbDiagnostics["metricsGpuOnly"]
        xgbMetrics = vbDiagnostics["metricsXgbOnly"]
        ptBlendMetrics = vbDiagnostics["metricsPointwiseBlend"]
        rankMetrics = vbDiagnostics["metricsWithLambdaRank"]

        print("\n" + "-" * 78)
        print(" SPLIT VB VALIDATION ABLATION SUMMARY (vs V3=0.81950, V4=0.81956)")
        print("-" * 78)
        print(
            f"  1. Pointwise LGB-31 Only:           AUC = {lgbMetrics['auc']:.5f} "
            f"(eventAuc = {lgbMetrics['eventAuc']:.5f}, withinAuc = {lgbMetrics['withinAuc']:.5f})"
        )
        print(
            f"  2. Deeper LGB-63 Only:              AUC = {deepMetrics['auc']:.5f} "
            f"(eventAuc = {deepMetrics['eventAuc']:.5f}, withinAuc = {deepMetrics['withinAuc']:.5f})"
        )
        print(
            f"  3. Oblivious CatBoost-8 Only:       AUC = {xgbMetrics['auc']:.5f} "
            f"(eventAuc = {xgbMetrics['eventAuc']:.5f}, withinAuc = {xgbMetrics['withinAuc']:.5f})"
        )
        print(
            f"  4. GPU Dual-Layer Transformer:      AUC = {gpuMetrics['auc']:.5f} "
            f"(eventAuc = {gpuMetrics['eventAuc']:.5f}, withinAuc = {gpuMetrics['withinAuc']:.5f})"
        )
        print(
            f"  5. Pointwise Neural+GBDT Backbone:  AUC = {ptBlendMetrics['auc']:.5f} "
            f"(eventAuc = {ptBlendMetrics['eventAuc']:.5f}, withinAuc = {ptBlendMetrics['withinAuc']:.5f})"
        )
        print(
            f"  6. + Slate Pairwise LambdaRank:     AUC = {rankMetrics['auc']:.5f} "
            f"(eventAuc = {rankMetrics['eventAuc']:.5f}, withinAuc = {rankMetrics['withinAuc']:.5f})"
        )
        print(
            f"  7. + Multi-Source Choice Solver:    AUC = {fullMetrics['auc']:.5f} "
            f"(eventAuc = {fullMetrics['eventAuc']:.5f}, withinAuc = {fullMetrics['withinAuc']:.5f})"
        )
        print(
            f"     95% Bootstrap CI: [{fullMetrics['aucCi95'][0]:.5f}, {fullMetrics['aucCi95'][1]:.5f}] | "
            f"Gain over V3 (0.81950): +{fullMetrics['auc'] - 0.81950:.5f}"
        )
        print("-" * 78)

        summaryReport["validationVB"] = vbDiagnostics
        if vbDiagnostics["lgbInfo"].get("refitRounds"):
            bestRecommendedRounds = max(950, int(vbDiagnostics["lgbInfo"]["refitRounds"]))
        del vbFrame

    if runFinal:
        print("\n--- Stage 2: Full 7-Day FINAL Split Training & Inference ---")
        finalFrame = buildOrLoadSplitFeatures(
            "FINAL", eventsFrame, candidatesFrame, arraysBundle, useCache=useCache
        )
        finalPredsFrame, finalDiagnostics = runHierarchicalStackerOnSplit(
            finalFrame, "FINAL", fixedLgbRounds=bestRecommendedRounds, reuseCachedModels=useCache
        )
        artifactsDirectory.mkdir(parents=True, exist_ok=True)
        finalPredsFrame.write_parquet(artifactsDirectory / "holdoutPredFINAL.parquet")
        del finalFrame

        print("\n--- Stage 3: Multi-Source Choice-Consistent Synthesis & Audit ---")
        outputSubmissionPath = packageRoot / "submission.csv"
        auditReport = blendFinalSubmission(
            finalPredsFrame,
            arraysBundle,
            outputSubmissionPath,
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

