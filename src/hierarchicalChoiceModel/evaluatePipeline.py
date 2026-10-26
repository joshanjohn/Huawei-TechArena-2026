import time
import numpy as np
import torch
from commonConfig import (
    trainDict,
    candidateItems,
    clickLabels,
    computeChronologicalSplit,
    computePooledMetrics,
    fetchAllClicks,
    baseTimestamp,
    secondsPerDay,
)
from latentEmbeddingEngine import (
    computeDegreeNormalizedSvd,
    computeFastIcaComponents,
    computeGraphPropagationVectors,
)
from featureEngineering import (
    computeEmpiricalSmoothedStatistics,
    extractTabularFeatures,
)
from neuralChoiceModel import (
    prepareNeuralTensors,
    fitNeuralChoiceModel,
    predictNeuralChoiceProbabilities,
)
from gradientBoostedChoiceModel import trainGradientBoostedCommittee

def runChronologicalEvaluation():
    print("======================================================================")
    print(" TechArena 2026 Phase 1: Chronological Validation Benchmark")
    print(" Target: Strict First-Event Protocol from INSTRUCTIONS.md")
    print("======================================================================\n")
    
    startTime = time.time()
    cutoffDay = 5
    fitIndices, heldOutIndices, firstEventIndices = computeChronologicalSplit(cutoffDay)
    
    print(f"Historical Fit Events (Days < {cutoffDay}): {len(fitIndices):,} events")
    print(f"Validation Target Events (First event per user): {len(firstEventIndices):,} events ({len(firstEventIndices)*10:,} rows)")
    
    # 1. Latent Embeddings from SVD
    print("\n[Step 1/5] Computing Degree-Normalized SVD & FastICA Projection...")
    allClicks = fetchAllClicks()
    fitClicks = allClicks[allClicks[:, 2] < baseTimestamp + cutoffDay * secondsPerDay]
    
    svdResults = computeDegreeNormalizedSvd(fitClicks, latentDimensions=14)
    userEmbeddings = svdResults["userEmbeddings"]
    itemEmbeddings = svdResults["itemEmbeddings"]
    clickMatrix = svdResults["clickMatrix"]
    
    icaComponents = computeFastIcaComponents(itemEmbeddings, clickMatrix, latentDimensions=14)
    
    # Estimated item and null biases from fit data
    itemClicks = np.bincount(candidateItems[fitIndices].ravel(), weights=clickLabels[fitIndices].ravel(), minlength=50000)
    itemImpressions = np.bincount(candidateItems[fitIndices].ravel(), minlength=50000)
    globalBaseRate = float(itemClicks.sum()) / float(max(1, itemImpressions.sum()))
    itemBiases = np.log((itemClicks + 10.0 * globalBaseRate) / (itemImpressions + 10.0)).astype(np.float32)
    
    userEventCount = np.bincount(trainDict["e_user"][fitIndices], minlength=54457)
    userClickCount = np.bincount(trainDict["e_user"][fitIndices], weights=clickLabels[fitIndices].sum(axis=1), minlength=54457)
    userActiveRate = (userClickCount + 3.15) / (userEventCount + 5.0)
    nullBiases = np.log(np.maximum(1e-4, 1.0 - userActiveRate) / np.maximum(1e-4, userActiveRate)).astype(np.float32)
    
    # Baseline SVD evaluation
    valUsers = trainDict["e_user"][firstEventIndices]
    valCands = candidateItems[firstEventIndices]
    valTrue = clickLabels[firstEventIndices]
    
    valBaseLogits = np.einsum("ed,ecd->ec", userEmbeddings[valUsers], itemEmbeddings[valCands]) + itemBiases[valCands]
    valNulls = nullBiases[valUsers]
    allValLogits = np.concatenate([valBaseLogits, valNulls[:, None]], axis=1)
    allValLogitsShifted = allValLogits - allValLogits.max(axis=1, keepdims=True)
    expVal = np.exp(allValLogitsShifted)
    baselineSvdProbs = expVal[:, :10] / expVal.sum(axis=1, keepdims=True)
    
    baselineMetrics = computePooledMetrics(valTrue, baselineSvdProbs)
    print(f" -> Baseline SVD Validation AUC: {baselineMetrics['pooledAuc']:.5f}")
    
    # 2. Graph Propagation Tensors
    print("\n[Step 2/5] Computing Bipartite Graph Propagation Tensors...")
    graphTensors = computeGraphPropagationVectors(
        userEmbeddings,
        itemEmbeddings,
        fitClicks,
        fitIndices,
        trainDict,
        candidateItems,
        clickLabels,
    )
    
    # 3. Neural Choice Head Training & Evaluation
    print("\n[Step 3/5] Training Neural Choice Head on MPS...")
    neuralTrainIndices = fitIndices[-150000:]
    tensorsTrain = prepareNeuralTensors(
        neuralTrainIndices,
        candidateItems[neuralTrainIndices],
        userEmbeddings,
        itemEmbeddings,
        itemBiases,
        nullBiases,
        trainDict,
    )
    tensorsVal = prepareNeuralTensors(
        firstEventIndices,
        candidateItems[firstEventIndices],
        userEmbeddings,
        itemEmbeddings,
        itemBiases,
        nullBiases,
        trainDict,
    )
    
    neuralModel = fitNeuralChoiceModel(tensorsTrain, clickLabels[neuralTrainIndices], numEpochs=4, batchSize=2048)
    neuralValProbs = predictNeuralChoiceProbabilities(neuralModel, tensorsVal)
    
    neuralMetrics = computePooledMetrics(valTrue, neuralValProbs)
    print(f" -> Neural Choice Head Validation AUC: {neuralMetrics['pooledAuc']:.5f}")
    
    # 4. Tabular GBDT Committee Training & Evaluation
    print("\n[Step 4/5] Extracting Out-of-Fold Tabular Features & Training GBDT Committee...")
    statsDict = computeEmpiricalSmoothedStatistics(fitIndices, candidateItems, clickLabels, trainDict)
    
    gbdtTrainIndices = fitIndices[-120000:]
    trainFeatures = extractTabularFeatures(
        gbdtTrainIndices,
        candidateItems[gbdtTrainIndices],
        userEmbeddings,
        itemEmbeddings,
        itemBiases,
        nullBiases,
        icaComponents,
        statsDict,
        graphTensors,
        trainDict,
    )
    trainLabels = clickLabels[gbdtTrainIndices].ravel()
    
    valFeatures = extractTabularFeatures(
        firstEventIndices,
        candidateItems[firstEventIndices],
        userEmbeddings,
        itemEmbeddings,
        itemBiases,
        nullBiases,
        icaComponents,
        statsDict,
        graphTensors,
        trainDict,
    )
    
    gbdtValProbs = trainGradientBoostedCommittee(trainFeatures, trainLabels, valFeatures, numSeeds=3)
    gbdtMetrics = computePooledMetrics(valTrue, gbdtValProbs)
    print(f" -> GBDT Committee Validation AUC: {gbdtMetrics['pooledAuc']:.5f}")
    
    # 5. Ensemble Blending
    print("\n[Step 5/5] Multi-Model Ensemble Blending...")
    blendedValProbs = 0.50 * neuralValProbs.ravel() + 0.50 * gbdtValProbs.ravel()
    blendedMetrics = computePooledMetrics(valTrue, blendedValProbs)
    
    print("\n" + "=" * 70)
    print("                    VALIDATION SCORECARD")
    print("=" * 70)
    print(f"Baseline Degree-Normalized SVD:   {baselineMetrics['pooledAuc']:.5f}")
    print(f"Neural Choice Head:              {neuralMetrics['pooledAuc']:.5f}")
    print(f"Tabular GBDT Committee:          {gbdtMetrics['pooledAuc']:.5f}")
    print(f"Dual Multi-Family Ensemble:      {blendedMetrics['pooledAuc']:.5f}")
    print(f"Total Pipeline Runtime:          {time.time() - startTime:.1f} seconds")
    print("=" * 70)

if __name__ == "__main__":
    runChronologicalEvaluation()
