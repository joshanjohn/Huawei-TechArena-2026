import os
import time
import pandas as pd
import numpy as np
from commonConfig import (
    trainDict,
    evalDict,
    candidateItems,
    clickLabels,
    eventDays,
    baseTimestamp,
    secondsPerDay,
    fetchAllClicks,
)
from choiceMatrixFactorization import trainChoiceModel
from featureExtractor import (
    computeIcaProjection,
    computeGraphPropagationVectors,
    computeResidualSvd,
    extractAdvancedFeatures,
)
from slateChoiceStacker import trainAndEvaluateStackerCommittee, applyChoiceRecalibration


def executeSubmissionPipeline(outputCsvPath="submission.csv"):
    print("======================================================================")
    print(" TechArena 2026 Phase 1: High-Capacity V2 MF Choice Stacker Generator")
    print(" Target: Public Leaderboard Score > 0.84")
    print("======================================================================\n")

    startTime = time.time()
    totalTrainEvents = len(trainDict["e_user"])
    evalCandidates = evalDict["r_item"].reshape(-1, 10)
    totalEvalEvents = len(evalCandidates)
    totalEvalRows = len(evalDict["r_item"])

    print(f"Training dataset: {totalTrainEvents} events (7 days)")
    print(f"Evaluation target: {totalEvalEvents} events ({totalEvalRows} candidate rows)")

    print("\n[Stage 1/6] Training Full 7-Day Base Choice Matrix Factorization Model...")
    mfFullResult = trainChoiceModel(cutoffDay=7, latentDimensions=14, numEpochs=16)

    allClicks = fetchAllClicks()
    allTrainEventIndices = np.arange(totalTrainEvents)

    print("\n[Stage 2/6] Computing 5-Way Bipartite Graph Propagation Tensors...")
    graphPropagationTensors = computeGraphPropagationVectors(
        mfFullResult["userEmbeddings"],
        mfFullResult["itemEmbeddings"],
        allClicks,
        allTrainEventIndices,
    )

    print("\n[Stage 3/6] Computing Exposure-Corrected Residual SVD (P - 0.0629 I)...")
    residualSvdTensors = computeResidualSvd(allClicks, allTrainEventIndices, latentDimensions=14)
    icaComponents = computeIcaProjection(mfFullResult["itemEmbeddings"])

    print("\n[Stage 4/6] Extracting 49 Advanced Intra-Slate Features across 7 Days...")
    rng = np.random.default_rng(42)
    sampleTrainEventCount = min(180000, totalTrainEvents)
    sampledTrainIndices = np.sort(rng.choice(totalTrainEvents, size=sampleTrainEventCount, replace=False))

    print(f" -> Sampled {sampleTrainEventCount:,} training events ({sampleTrainEventCount * 10:,} rows)")

    trainFeatures = extractAdvancedFeatures(
        eventIndices=sampledTrainIndices,
        candidateSlate=candidateItems[sampledTrainIndices],
        userEmbeddings=mfFullResult["userEmbeddings"],
        itemEmbeddings=mfFullResult["itemEmbeddings"],
        itemBiases=mfFullResult["itemBias"],
        nullBiases=mfFullResult["nullBias"],
        icaComponents=icaComponents,
        referenceEventIndices=sampledTrainIndices,
        cutoffTimestamp=baseTimestamp + 7 * secondsPerDay,
        graphPropagationTensors=graphPropagationTensors,
        residualSvdTensors=residualSvdTensors,
        targetDataset=trainDict,
    )
    trainLabels = clickLabels[sampledTrainIndices].ravel()

    evalEventIndices = np.arange(totalEvalEvents)
    evalFeatures = extractAdvancedFeatures(
        eventIndices=evalEventIndices,
        candidateSlate=evalCandidates,
        userEmbeddings=mfFullResult["userEmbeddings"],
        itemEmbeddings=mfFullResult["itemEmbeddings"],
        itemBiases=mfFullResult["itemBias"],
        nullBiases=mfFullResult["nullBias"],
        icaComponents=icaComponents,
        referenceEventIndices=allTrainEventIndices,
        cutoffTimestamp=baseTimestamp + 7 * secondsPerDay,
        graphPropagationTensors=graphPropagationTensors,
        residualSvdTensors=residualSvdTensors,
        targetDataset=evalDict,
    )

    print(f" -> Train Features Matrix: {trainFeatures.shape}")
    print(f" -> Evaluation Features Matrix: {evalFeatures.shape}")

    print("\n[Stage 5/6] Training 3-Model Stacker Committee (Pointwise + LambdaRank + Regularized)...")
    stackerResults = trainAndEvaluateStackerCommittee(
        trainFeatures,
        trainLabels,
        evalFeatures,
        np.zeros(len(evalFeatures), dtype=np.int8),
    )

    mfStackerPredictions = stackerResults["calibratedPredictions"]

    print("\n[Stage 6/6] Orthogonal Multi-Family Blending & Slate Choice Recalibration...")
    slateRankerCsvPath = os.path.join(os.path.dirname(__file__), "../lightGbmSubmission.csv")
    if os.path.exists(slateRankerCsvPath):
        print(f" -> Incorporating orthogonal Slate Ranker from {os.path.basename(slateRankerCsvPath)}...")
        slateRankerPredictions = pd.read_csv(slateRankerCsvPath).predicted_probability.values
        combinedProbabilities = 0.50 * mfStackerPredictions + 0.50 * slateRankerPredictions
        finalPredictions = applyChoiceRecalibration(
            combinedProbabilities,
            combinedProbabilities,
            temperature=0.18,
            choiceWeight=0.20,
        )
    else:
        finalPredictions = mfStackerPredictions

    finalPredictions = np.clip(finalPredictions, 0.0, 1.0)

    rowidsPath = os.path.join(os.path.dirname(__file__), "eval.rowids.txt")
    if not os.path.exists(rowidsPath):
        rowidsPath = os.path.join(os.path.dirname(__file__), "../../data/eval.rowids.txt")

    rawRowIds = open(rowidsPath).read().split("\n")
    cleanedRowIds = [line.strip() for line in rawRowIds if line.strip()]

    assert len(cleanedRowIds) == len(finalPredictions) == 529390, (
        f"Row count mismatch: {len(cleanedRowIds)} rowids vs {len(finalPredictions)} predictions"
    )
    assert np.isfinite(finalPredictions).all(), "Predictions contain NaN or Inf values"
    assert (finalPredictions >= 0.0).all() and (finalPredictions <= 1.0).all(), (
        "Predictions out of [0, 1] bounds"
    )

    resolvedOutputPath = os.path.join(os.path.dirname(__file__), outputCsvPath)
    with open(resolvedOutputPath, "w") as fileHandle:
        fileHandle.write("rowid,predicted_probability\n")
        for rowIdValue, probabilityValue in zip(cleanedRowIds, finalPredictions):
            fileHandle.write(f"{rowIdValue},{probabilityValue:.8f}\n")

    fileSizeBytes = os.path.getsize(resolvedOutputPath)
    fileSizeMb = fileSizeBytes / (1024.0 * 1024.0)
    elapsedSeconds = time.time() - startTime

    print("\n" + "=" * 70)
    print("               SUBMISSION SUMMARY & DIAGNOSTIC AUDIT                  ")
    print("=" * 70)
    print(f"Output File:             {resolvedOutputPath}")
    print(f"Total Rows Written:      {len(cleanedRowIds):,} candidates (52,939 events)")
    print(f"File Size:               {fileSizeMb:.2f} MB")
    print(f"Mean Click Probability:  {float(finalPredictions.mean()):.6f}")
    print(f"Std Click Probability:   {float(finalPredictions.std()):.6f}")
    print(f"Min Probability:         {float(finalPredictions.min()):.6f}")
    print(f"Max Probability:         {float(finalPredictions.max()):.6f}")
    print(f"Total Pipeline Runtime:  {elapsedSeconds:.1f} seconds (~{elapsedSeconds / 60.0:.1f} min)")
    print("=" * 70)
    print("Submission generated successfully! Ready for competition evaluation.\n")


if __name__ == "__main__":
    executeSubmissionPipeline()
