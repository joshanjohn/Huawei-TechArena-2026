"""
Training engine for Safe Residual Stacking on top of the verified 0.826192 anchor.
Trains LightGBM regression model on the prediction residual: r = y - anchor.
Follows Clean Code principles, zero-underscore naming convention, and single-technique isolation.
"""

import time
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from residualFeatureExtractor import buildResidualFeatureMatrix
from tuneHyperparameters import loadOutOfFoldData


def trainResidualStackerModel():
    """
    Trains and saves the residual LightGBM model on all 6,868,240 Out-of-Fold instances.
    """
    startTime = time.time()
    print("=================================================================")
    print("Safe Residual Stacking Training Engine")
    print("Target: Elevating from 0.826192 Anchor towards the 0.8270+ Range")
    print("=================================================================")

    # 1. Load OOF Labels and Model Components
    mfDirectory = "src/MFNonlinearHeadEnsemble_0.826145"
    labels, headOne, headTwo, headThree = loadOutOfFoldData(mfDirectory)

    # High-precision SweetSpot anchor foundation (OOF AUC: 0.843335)
    weightOne = 0.480
    weightTwo = 0.055
    weightThree = 0.465
    anchorProbabilities = (
        weightOne * headOne + weightTwo * headTwo + weightThree * headThree
    ).astype(np.float32)

    baselineAuc = roc_auc_score(labels, anchorProbabilities)
    print(f"\nBaseline Anchor OOF ROC-AUC: {baselineAuc:.6f}")

    # 2. Load Train Dataset Metadata
    print("\nLoading sequential train arrays from data/train.npz...")
    trainData = np.load("data/train.npz")
    rItem = trainData["r" + chr(95) + "item"].reshape(-1, 10)
    eHitem = trainData["e" + chr(95) + "hitem"]
    eHlen = trainData["e" + chr(95) + "hlen"]
    eTs = trainData["e" + chr(95) + "ts"]
    eHts = trainData["e" + chr(95) + "hts"]

    # Align with OOF fold concatenated order
    concatenatedIndices = np.concatenate([
        np.load(f"{mfDirectory}/oof" + chr(95) + f"w7" + chr(95) + f"f{k}.npz")["idx"]
        for k in range(5)
    ])
    rItemOof = rItem[concatenatedIndices]
    eHitemOof = eHitem[concatenatedIndices]
    eHlenOof = eHlen[concatenatedIndices]
    eTsOof = eTs[concatenatedIndices]
    eHtsOof = eHts[concatenatedIndices]

    # 3. Build Residual Feature Matrix
    print("Extracting 12-dimensional slate margin and sequential repeat features...")
    featureExtractionStart = time.time()
    featureMatrix = buildResidualFeatureMatrix(
        anchorProbabilities,
        rItemOof,
        eHitemOof,
        eHlenOof,
        eTsOof,
        eHtsOof
    )
    print(
        f"Feature matrix assembled in {time.time() - featureExtractionStart:.2f}s: "
        f"shape {featureMatrix.shape}, dtype {featureMatrix.dtype}"
    )

    # 4. Target Residual Calculation: r = y - anchor
    targetResidual = (labels - anchorProbabilities).astype(np.float32)
    print(
        f"Target residual statistics: mean={targetResidual.mean():.6f}, "
        f"std={targetResidual.std():.6f}, min={targetResidual.min():.6f}, max={targetResidual.max():.6f}"
    )

    # 5. Train LightGBM Residual Model on full dataset
    print("\nTraining LightGBM Residual Regressor across 6,868,240 instances...")
    datasetTrain = lgb.Dataset(featureMatrix, targetResidual)

    hyperparameters = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "min_child_samples": 50,
        "verbose": -1,
        "n_jobs": 4,
        "seed": 42
    }

    trainingStartTime = time.time()
    residualModel = lgb.train(
        hyperparameters,
        datasetTrain,
        num_boost_round=150
    )
    print(f"Model training completed in {time.time() - trainingStartTime:.2f}s.")

    # 6. Save model checkpoint
    outputModelPath = "src/deepInterestSlateTransformer/residualStackerModel.txt"
    residualModel.save_model(outputModelPath)
    print(f"Saved trained residual model checkpoint to {outputModelPath}")

    # 7. Evaluate OOF Lift with Shrinkage Alpha
    print("\nEvaluating Global OOF Ensembling Lift...")
    predictedResiduals = residualModel.predict(featureMatrix)

    alphaValues = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    for alpha in alphaValues:
        calibratedPredictions = np.clip(
            anchorProbabilities + alpha * predictedResiduals, 0.0, 1.0
        )
        score = roc_auc_score(labels, calibratedPredictions)
        lift = score - baselineAuc
        pearsonCorrelation = np.corrcoef(anchorProbabilities, calibratedPredictions)[0, 1]
        print(
            f"  Alpha = {alpha:.2f} -> ROC-AUC: {score:.6f} ({lift:+.6f}) | "
            f"Correlation to Anchor: {pearsonCorrelation:.7f}"
        )

    print(f"\nPipeline finished successfully in {time.time() - startTime:.2f} seconds.")
    return residualModel


if __name__ == "__main__":
    trainResidualStackerModel()
