import time
import numpy as np
from commonConfig import (
    trainDict,
    candidateItems,
    clickLabels,
    eventDays,
    baseTimestamp,
    secondsPerDay,
    splitEventsByDay,
    computeSlateMetrics,
)
from choiceMatrixFactorization import trainChoiceModel
from featureExtractor import computeIcaProjection, extractAdvancedFeatures
from slateChoiceStacker import trainAndEvaluateStackerCommittee


def runBenchmarkComparison():
    print("======================================================================")
    print(" TechArena 2026 Phase 1: Baseline vs Improved Model Comparison")
    print(" Protocol: First Event per User After Day-5 Cutoff (P(5) Evaluation)")
    print("======================================================================\n")

    startTime = time.time()
    fitIndicesDay5, testIndicesDay5, firstEventIndicesDay5 = splitEventsByDay(5)
    validationLabels = clickLabels[firstEventIndicesDay5].ravel()

    print(f"Validation target: {len(firstEventIndicesDay5)} held-out Day-5 first events")

    print("\n[Stage 1/4] Training Base Choice Matrix Factorization (Cutoff Day 5)...")
    mfResultDay5 = trainChoiceModel(cutoffDay=5, latentDimensions=14, numEpochs=16)
    baseMfPredictions = mfResultDay5["probabilities"].ravel()
    baseMfMetrics = computeSlateMetrics(validationLabels, baseMfPredictions)

    print(f" -> Base MF Validation ROC AUC: {baseMfMetrics['auc']:.5f}")
    print(f" -> Base MF Top-1 Slate Accuracy: {baseMfMetrics['top1'] * 100:.2f}%")
    print(f" -> Base MF Top-3 Slate Accuracy: {baseMfMetrics['top3'] * 100:.2f}%")
    print(f" -> Base MF Top-5 Slate Accuracy: {baseMfMetrics['top5'] * 100:.2f}%")
    print(f" -> Base MF MRR: {baseMfMetrics['mrr']:.4f}")

    print("\n[Stage 2/4] Training Out-of-Fold Model (Cutoff Day 4) for Stacker Training...")
    mfResultDay4 = trainChoiceModel(cutoffDay=4, latentDimensions=14, numEpochs=16)

    day4EventIndices = np.flatnonzero(eventDays == 4)
    day0to3EventIndices = np.flatnonzero(eventDays < 4)
    day0to4EventIndices = np.flatnonzero(eventDays < 5)

    print(f" -> Out-of-fold training events on Day 4: {len(day4EventIndices)}")

    print("\n[Stage 3/4] Extracting 32 Advanced Intra-Slate Features (OOF Train vs Day 5 Test)...")
    icaComponents = computeIcaProjection(mfResultDay5["itemEmbeddings"])

    trainFeatures = extractAdvancedFeatures(
        eventIndices=day4EventIndices,
        candidateSlate=candidateItems[day4EventIndices],
        userEmbeddings=mfResultDay4["userEmbeddings"],
        itemEmbeddings=mfResultDay4["itemEmbeddings"],
        itemBiases=mfResultDay4["itemBias"],
        nullBiases=mfResultDay4["nullBias"],
        icaComponents=icaComponents,
        referenceEventIndices=day0to3EventIndices,
        cutoffTimestamp=baseTimestamp + 4 * secondsPerDay,
    )
    trainLabels = clickLabels[day4EventIndices].ravel()

    validationFeatures = extractAdvancedFeatures(
        eventIndices=firstEventIndicesDay5,
        candidateSlate=candidateItems[firstEventIndicesDay5],
        userEmbeddings=mfResultDay5["userEmbeddings"],
        itemEmbeddings=mfResultDay5["itemEmbeddings"],
        itemBiases=mfResultDay5["itemBias"],
        nullBiases=mfResultDay5["nullBias"],
        icaComponents=icaComponents,
        referenceEventIndices=day0to4EventIndices,
        cutoffTimestamp=baseTimestamp + 5 * secondsPerDay,
    )

    print(f" -> OOF Train Features Shape: {trainFeatures.shape}")
    print(f" -> Validation Features Shape: {validationFeatures.shape}")

    print("\n[Stage 4/4] Training Dual-Committee Stacker (Pointwise GBDT + LambdaRank + Choice Recalibration)...")
    stackerResults = trainAndEvaluateStackerCommittee(
        trainFeatures, trainLabels, validationFeatures, validationLabels
    )

    pointwiseMetrics = stackerResults["pointwiseMetrics"]
    calibratedMetrics = stackerResults["calibratedMetrics"]

    elapsedTime = time.time() - startTime

    print("\n======================================================================")
    print("                    FINAL BENCHMARK COMPARISON TABLE                  ")
    print("======================================================================")
    print(f"{'Metric':<30} | {'Base MF':<12} | {'Pointwise GBDT':<14} | {'V2 Calibrated':<14} | {'Gain':<10}")
    print("-" * 88)

    metricsList = [
        ("Pooled ROC AUC", "auc", "{:.5f}"),
        ("Top-1 Slate Accuracy (%)", "top1", "{:.2%}"),
        ("Top-2 Slate Accuracy (%)", "top2", "{:.2%}"),
        ("Top-3 Slate Accuracy (%)", "top3", "{:.2%}"),
        ("Top-4 Slate Accuracy (%)", "top4", "{:.2%}"),
        ("Top-5 Slate Accuracy (%)", "top5", "{:.2%}"),
        ("Mean Reciprocal Rank (MRR)", "mrr", "{:.4f}"),
    ]

    for label, metricKey, formatString in metricsList:
        baseVal = baseMfMetrics[metricKey]
        ptVal = pointwiseMetrics[metricKey]
        calVal = calibratedMetrics[metricKey]
        delta = calVal - baseVal

        baseStr = formatString.format(baseVal)
        ptStr = formatString.format(ptVal)
        calStr = formatString.format(calVal)
        deltaStr = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"

        print(f"{label:<30} | {baseStr:<12} | {ptStr:<14} | {calStr:<14} | {deltaStr:<10}")

    print("======================================================================")
    print(f"Total Evaluation Time: {elapsedTime:.1f} seconds")

    np.savez(
        "comparisonResults.npz",
        baseMf=baseMfPredictions,
        pointwise=stackerResults["pointwisePredictions"],
        calibrated=stackerResults["calibratedPredictions"],
        labels=validationLabels,
    )
    print("Saved comparisonResults.npz successfully.\n")


if __name__ == "__main__":
    runBenchmarkComparison()
