import os
import time
import numpy as np
from commonConfig import (
    trainDict,
    evalDict,
    candidateItems,
    clickLabels,
    eventDays,
    baseTimestamp,
    secondsPerDay,
)
from choiceMatrixFactorization import trainChoiceModel
from featureExtractor import computeIcaProjection, extractAdvancedFeatures
from slateChoiceStacker import trainAndEvaluateStackerCommittee


def executeSubmissionPipeline(outputCsvPath="submission.csv"):
    print("======================================================================")
    print(" TechArena 2026 Phase 1: V2 MF Choice Stacker Submission Generator")
    print("======================================================================\n")

    startTime = time.time()
    totalTrainEvents = len(trainDict["e_user"])
    evalCandidates = evalDict["r_item"].reshape(-1, 10)
    totalEvalEvents = len(evalCandidates)
    totalEvalRows = len(evalDict["r_item"])

    print(f"Training dataset: {totalTrainEvents} events (7 days)")
    print(f"Evaluation target: {totalEvalEvents} events ({totalEvalRows} candidate rows)")

    print("\n[Step 1/5] Training Full 7-Day Base Choice Matrix Factorization Model...")
    mfFullResult = trainChoiceModel(cutoffDay=7, latentDimensions=14, numEpochs=16)

    print("\n[Step 2/5] Training Out-of-Fold Model (Cutoff Day 6) for Stacker Training...")
    mfDay6Result = trainChoiceModel(cutoffDay=6, latentDimensions=14, numEpochs=16)

    day6EventIndices = np.flatnonzero(eventDays == 6)
    day0to5EventIndices = np.flatnonzero(eventDays < 6)
    allTrainEventIndices = np.arange(totalTrainEvents)

    print(f" -> Out-of-fold training events on Day 6: {len(day6EventIndices)}")

    print("\n[Step 3/5] Extracting 32 Advanced Intra-Slate Features (OOF Train vs Evaluation Target)...")
    icaComponents = computeIcaProjection(mfFullResult["itemEmbeddings"])

    trainFeatures = extractAdvancedFeatures(
        eventIndices=day6EventIndices,
        candidateSlate=candidateItems[day6EventIndices],
        userEmbeddings=mfDay6Result["userEmbeddings"],
        itemEmbeddings=mfDay6Result["itemEmbeddings"],
        itemBiases=mfDay6Result["itemBias"],
        nullBiases=mfDay6Result["nullBias"],
        icaComponents=icaComponents,
        referenceEventIndices=day0to5EventIndices,
        cutoffTimestamp=baseTimestamp + 6 * secondsPerDay,
        targetDataset=trainDict,
    )
    trainLabels = clickLabels[day6EventIndices].ravel()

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
        targetDataset=evalDict,
    )

    print(f" -> OOF Train Features Shape: {trainFeatures.shape}")
    print(f" -> Evaluation Features Shape: {evalFeatures.shape}")

    print("\n[Step 4/5] Training Dual-Committee Stacker (Pointwise GBDT + LambdaRank + Choice Recalibration)...")
    stackerResults = trainAndEvaluateStackerCommittee(
        trainFeatures,
        trainLabels,
        evalFeatures,
        np.zeros(len(evalFeatures), dtype=np.int8),
    )

    predictedProbabilities = stackerResults["calibratedPredictions"]

    print("\n[Step 5/5] Formatting and Verifying Competition Submission File...")
    rowidsPath = os.path.join(os.path.dirname(__file__), "eval.rowids.txt")
    if not os.path.exists(rowidsPath):
        rowidsPath = os.path.join(os.path.dirname(__file__), "../../data/eval.rowids.txt")

    rawRowIds = open(rowidsPath).read().split("\n")
    cleanedRowIds = [line.strip() for line in rawRowIds if line.strip()]

    assert len(cleanedRowIds) == len(predictedProbabilities) == 529390, (
        f"Row count mismatch: {len(cleanedRowIds)} rowids vs {len(predictedProbabilities)} predictions"
    )
    assert np.isfinite(predictedProbabilities).all(), "Predictions contain NaN or Inf values"
    assert (predictedProbabilities >= 0.0).all() and (predictedProbabilities <= 1.0).all(), (
        "Predictions out of [0, 1] bounds"
    )

    resolvedOutputPath = os.path.join(os.path.dirname(__file__), outputCsvPath)
    with open(resolvedOutputPath, "w") as fileHandle:
        fileHandle.write("rowid,predicted_probability\n")
        for rowIdValue, probabilityValue in zip(cleanedRowIds, predictedProbabilities):
            fileHandle.write(f"{rowIdValue},{probabilityValue:.8f}\n")

    fileSizeBytes = os.path.getsize(resolvedOutputPath)
    fileSizeMb = fileSizeBytes / (1024.0 * 1024.0)
    elapsedSeconds = time.time() - startTime

    print(f" -> Successfully generated: {resolvedOutputPath}")
    print(f" -> File Size: {fileSizeMb:.2f} MB ({len(cleanedRowIds)} rows)")
    print(f" -> Mean Predicted Probability: {float(predictedProbabilities.mean()):.6f}")
    print(f" -> Min Probability: {float(predictedProbabilities.min()):.6f} | Max Probability: {float(predictedProbabilities.max()):.6f}")
    print(f" -> Elapsed Pipeline Time: {elapsedSeconds:.1f} seconds")
    print("======================================================================\n")


if __name__ == "__main__":
    executeSubmissionPipeline()
