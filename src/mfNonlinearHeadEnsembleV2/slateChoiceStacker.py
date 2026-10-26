import numpy as np
import lightgbm as lgb
from commonConfig import computeRocAuc, computeSlateMetrics


def trainPointwiseStacker(
    trainFeatures,
    trainLabels,
    validationFeatures,
    numTrees=450,
    learningRate=0.035,
    numLeaves=63,
    minDataInLeaf=150,
    seedValue=42,
):
    hyperParameters = {
        "objective": "binary",
        "learning_rate": learningRate,
        "num_leaves": numLeaves,
        "min_data_in_leaf": minDataInLeaf,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
        "verbose": -1,
        "seed": seedValue,
    }

    trainDataset = lgb.Dataset(trainFeatures, label=trainLabels)
    booster = lgb.train(hyperParameters, trainDataset, num_boost_round=numTrees)
    predictions = booster.predict(validationFeatures)
    return predictions, booster


def trainPairwiseLambdaRanker(
    trainFeatures,
    trainLabels,
    validationFeatures,
    numTrees=350,
    learningRate=0.035,
    numLeaves=31,
    minDataInLeaf=80,
    seedValue=42,
):
    numTrainEvents = len(trainLabels) // 10
    groupSizes = [10] * numTrainEvents

    hyperParameters = {
        "objective": "lambdarank",
        "learning_rate": learningRate,
        "num_leaves": numLeaves,
        "min_data_in_leaf": minDataInLeaf,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "eval_at": [1, 3, 5],
        "verbose": -1,
        "seed": seedValue,
    }

    trainDataset = lgb.Dataset(trainFeatures, label=trainLabels, group=groupSizes)
    booster = lgb.train(hyperParameters, trainDataset, num_boost_round=numTrees)
    rankScores = booster.predict(validationFeatures)

    slateScores = rankScores.reshape(-1, 10)
    slateMin = slateScores.min(axis=1, keepdims=True)
    slateMax = slateScores.max(axis=1, keepdims=True)
    normalizedScores = (slateScores - slateMin) / (slateMax - slateMin + 1e-6)
    return normalizedScores.ravel(), booster


def trainRegularizedStructureRanker(
    trainFeatures,
    trainLabels,
    validationFeatures,
    numTrees=350,
    learningRate=0.04,
    numLeaves=31,
    minDataInLeaf=100,
    seedValue=123,
):
    hyperParameters = {
        "objective": "binary",
        "learning_rate": learningRate,
        "num_leaves": numLeaves,
        "min_data_in_leaf": minDataInLeaf,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "reg_alpha": 0.5,
        "lambda_l2": 2.0,
        "verbose": -1,
        "seed": seedValue,
    }

    trainDataset = lgb.Dataset(trainFeatures, label=trainLabels)
    booster = lgb.train(hyperParameters, trainDataset, num_boost_round=numTrees)
    predictions = booster.predict(validationFeatures)
    return predictions, booster


def applyChoiceRecalibration(pointwiseProbabilities, rankingScores, temperature=0.18, choiceWeight=0.25):
    slateProbabilities = pointwiseProbabilities.reshape(-1, 10)
    slateRanks = rankingScores.reshape(-1, 10)

    slateMax = slateRanks.max(axis=1, keepdims=True)
    marginScores = slateRanks - slateMax
    exponentiatedMargins = np.exp(marginScores / temperature)
    choiceProbabilities = exponentiatedMargins / exponentiatedMargins.sum(axis=1, keepdims=True)

    eventClickHurdle = slateProbabilities.sum(axis=1, keepdims=True)
    conditionalProbabilities = choiceProbabilities * np.clip(eventClickHurdle, 0.05, 0.95)

    recalibrated = (1.0 - choiceWeight) * slateProbabilities + choiceWeight * conditionalProbabilities
    return recalibrated.ravel()


def trainAndEvaluateStackerCommittee(trainFeatures, trainLabels, validationFeatures, validationLabels):
    seeds = [10, 20, 30]
    pointwiseList = []
    pairwiseList = []
    regularizedList = []

    for seedIndex in seeds:
        ptPreds, _ = trainPointwiseStacker(
            trainFeatures, trainLabels, validationFeatures, seedValue=seedIndex
        )
        pwPreds, _ = trainPairwiseLambdaRanker(
            trainFeatures, trainLabels, validationFeatures, seedValue=seedIndex
        )
        regPreds, _ = trainRegularizedStructureRanker(
            trainFeatures, trainLabels, validationFeatures, seedValue=seedIndex + 100
        )
        pointwiseList.append(ptPreds)
        pairwiseList.append(pwPreds)
        regularizedList.append(regPreds)

    averagedPointwise = np.mean(pointwiseList, axis=0)
    averagedPairwise = np.mean(pairwiseList, axis=0)
    averagedRegularized = np.mean(regularizedList, axis=0)

    blendedPredictions = 0.50 * averagedPointwise + 0.30 * averagedPairwise + 0.20 * averagedRegularized
    finalCalibratedPredictions = applyChoiceRecalibration(averagedPointwise, blendedPredictions)

    pointwiseMetrics = computeSlateMetrics(validationLabels, averagedPointwise)
    calibratedMetrics = computeSlateMetrics(validationLabels, finalCalibratedPredictions)

    return {
        "pointwisePredictions": averagedPointwise,
        "calibratedPredictions": finalCalibratedPredictions,
        "pointwiseMetrics": pointwiseMetrics,
        "calibratedMetrics": calibratedMetrics,
    }
