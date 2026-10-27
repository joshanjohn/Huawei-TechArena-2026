"""Gradient boosted choice committee with intra-slate discrete choice recalibration.

Combines high-capacity non-linear decision trees with structural regularized estimators
and applies intra-slate choice recalibration to optimize margin discrimination and pooled ROC AUC.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from dataConfig import (
    defaultIntraSlateTemperature,
    defaultRandomSeed,
    totalCandidatesPerSlate,
)


@dataclass
class CommitteeConfig:
    """Hyperparameters for dual gradient-boosted committee."""
    modelOneTrees: int = 450
    modelOneLearningRate: float = 0.04
    modelOneLeaves: int = 63
    modelOneMinChildSamples: int = 30
    modelOneSubsample: float = 0.85
    modelOneColsample: float = 0.85
    modelOneL1: float = 0.10
    modelOneL2: float = 1.00

    modelTwoTrees: int = 350
    modelTwoLearningRate: float = 0.045
    modelTwoLeaves: int = 31
    modelTwoMinChildSamples: int = 50
    modelTwoSubsample: float = 0.80
    modelTwoColsample: float = 0.80
    modelTwoL1: float = 0.50
    modelTwoL2: float = 2.00

    committeeBlendWeightOne: float = 0.60
    choiceRecalibrationWeight: float = 0.28
    choiceTemperature: float = defaultIntraSlateTemperature
    baseClickProbability: float = 0.0629
    randomSeed: int = defaultRandomSeed


@dataclass
class SlateEvaluationMetrics:
    """Encapsulates pooled AUC, classification accuracy, and intra-slate ranking metrics."""
    rocAuc: float
    accuracy: float
    topOneAccuracy: float
    topTwoAccuracy: float
    topThreeAccuracy: float
    topFourAccuracy: float
    topFiveAccuracy: float
    meanReciprocalRank: float


class GradientBoostedChoiceCommittee:
    """Dual-model LightGBM committee with discrete intra-slate choice recalibration."""

    def __init__(self, config: Optional[CommitteeConfig] = None):
        self.config = config if config is not None else CommitteeConfig()
        self.modelOne: Optional[lgb.LGBMClassifier] = None
        self.modelTwo: Optional[lgb.LGBMClassifier] = None

    def fit(
        self,
        trainingFeatures: np.ndarray,
        trainingLabels: np.ndarray,
        validationFeatures: Optional[np.ndarray] = None,
        validationLabels: Optional[np.ndarray] = None,
    ) -> None:
        """Fits both committee models on tabular candidate features."""
        print(f"Training Committee Model 1 (Deep Capacity Ranker, leaves={self.config.modelOneLeaves})...")
        self.modelOne = lgb.LGBMClassifier(
            n_estimators=self.config.modelOneTrees,
            learning_rate=self.config.modelOneLearningRate,
            num_leaves=self.config.modelOneLeaves,
            min_child_samples=self.config.modelOneMinChildSamples,
            subsample=self.config.modelOneSubsample,
            colsample_bytree=self.config.modelOneColsample,
            reg_alpha=self.config.modelOneL1,
            reg_lambda=self.config.modelOneL2,
            random_state=self.config.randomSeed,
            n_jobs=-1,
        )
        self.modelOne.fit(trainingFeatures, trainingLabels)

        print(f"Training Committee Model 2 (Regularized Structure Ranker, leaves={self.config.modelTwoLeaves})...")
        self.modelTwo = lgb.LGBMClassifier(
            n_estimators=self.config.modelTwoTrees,
            learning_rate=self.config.modelTwoLearningRate,
            num_leaves=self.config.modelTwoLeaves,
            min_child_samples=self.config.modelTwoMinChildSamples,
            subsample=self.config.modelTwoSubsample,
            colsample_bytree=self.config.modelTwoColsample,
            reg_alpha=self.config.modelTwoL1,
            reg_lambda=self.config.modelTwoL2,
            random_state=self.config.randomSeed + 100,
            n_jobs=-1,
        )
        self.modelTwo.fit(trainingFeatures, trainingLabels)

    def predictRaw(self, featureMatrix: np.ndarray) -> np.ndarray:
        """Computes blended raw probability predictions from both committee members."""
        if self.modelOne is None or self.modelTwo is None:
            raise RuntimeError("Committee models must be fitted before predicting.")

        predictionsOne = self.modelOne.predict_proba(featureMatrix)[:, 1]
        predictionsTwo = self.modelTwo.predict_proba(featureMatrix)[:, 1]

        w1 = self.config.committeeBlendWeightOne
        w2 = 1.0 - w1
        blended = w1 * predictionsOne + w2 * predictionsTwo
        return blended

    def predictCalibrated(self, featureMatrix: np.ndarray) -> np.ndarray:
        """Applies intra-slate choice recalibration to raw ensemble predictions."""
        rawPredictions = self.predictRaw(featureMatrix)
        calibrated = self.recalibrateSlates(rawPredictions)
        return calibrated

    def recalibrateSlates(self, flatProbabilities: np.ndarray) -> np.ndarray:
        """Applies discrete choice softmax scaling across 10-candidate slates."""
        numEvents = len(flatProbabilities) // totalCandidatesPerSlate
        slateMatrix = flatProbabilities.reshape(numEvents, totalCandidatesPerSlate)

        slateMax = slateMatrix.max(axis=1, keepdims=True)
        margins = slateMatrix - slateMax
        scaledExp = np.exp(self.config.choiceTemperature * margins)
        choiceSoftmax = scaledExp / np.maximum(1e-6, scaledExp.sum(axis=1, keepdims=True))

        recalibratedMatrix = (
            (1.0 - self.config.choiceRecalibrationWeight) * slateMatrix
            + self.config.choiceRecalibrationWeight * choiceSoftmax * self.config.baseClickProbability
        )

        flatCalibrated = np.clip(recalibratedMatrix.ravel(), 0.0, 1.0)
        return flatCalibrated

    @staticmethod
    def evaluateMetrics(trueLabels: np.ndarray, predictedProbabilities: np.ndarray) -> SlateEvaluationMetrics:
        """Computes comprehensive ROC AUC, accuracy, and intra-slate recommendation metrics."""
        rocAuc = float(roc_auc_score(trueLabels, predictedProbabilities))

        # Binary accuracy at standard 0.50 threshold
        binaryPredictions = (predictedProbabilities >= 0.50).astype(int)
        accuracy = float(accuracy_score(trueLabels, binaryPredictions))

        # Intra-slate accuracy metrics on clicked events
        slateLabels = trueLabels.reshape(-1, totalCandidatesPerSlate)
        slateScores = predictedProbabilities.reshape(-1, totalCandidatesPerSlate)
        hasClickMask = slateLabels.sum(axis=1) > 0

        if np.any(hasClickMask):
            clickedSlates = slateLabels[hasClickMask]
            clickedScores = slateScores[hasClickMask]
            targetIndices = clickedSlates.argmax(axis=1)
            rankedIndices = np.argsort(-clickedScores, axis=1)

            topOne = float(np.mean(rankedIndices[:, 0] == targetIndices))
            topTwo = float(np.mean(np.any(rankedIndices[:, :2] == targetIndices[:, None], axis=1)))
            topThree = float(np.mean(np.any(rankedIndices[:, :3] == targetIndices[:, None], axis=1)))
            topFour = float(np.mean(np.any(rankedIndices[:, :4] == targetIndices[:, None], axis=1)))
            topFive = float(np.mean(np.any(rankedIndices[:, :5] == targetIndices[:, None], axis=1)))

            rankMatches = rankedIndices == targetIndices[:, None]
            reciprocalRanks = 1.0 / (np.where(rankMatches)[1] + 1.0)
            mrr = float(np.mean(reciprocalRanks))
        else:
            topOne = topTwo = topThree = topFour = topFive = mrr = 0.0

        return SlateEvaluationMetrics(
            rocAuc=rocAuc,
            accuracy=accuracy,
            topOneAccuracy=topOne,
            topTwoAccuracy=topTwo,
            topThreeAccuracy=topThree,
            topFourAccuracy=topFour,
            topFiveAccuracy=topFive,
            meanReciprocalRank=mrr,
        )
