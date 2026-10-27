"""Configuration parameters and path definitions for the deep slate choice ranker."""

from pathlib import Path

packageDirectory = Path(__file__).resolve().parent
projectRoot = packageDirectory.parent.parent
dataDirectory = projectRoot / "data"

trainDataPath = dataDirectory / "train.npz"
evalDataPath = dataDirectory / "eval.npz"
evalRowIdsPath = dataDirectory / "eval.rowids.txt"
trainCsvPath = dataDirectory / "train.csv"
evalCsvPath = dataDirectory / "evaluation.csv"

submissionOutputPath = packageDirectory / "submission.csv"
rootSubmissionPath = projectRoot / "submission.csv"

# Global dataset parameters
totalCandidatesPerSlate = 10
maximumHistoryClicks = 20
totalItemCount = 50000
totalUserCount = 54456

# Latent space and exposure-corrected SVD parameters
latentDimensions = 12
userPrior = 12.0
itemPrior = 25.0
repeatDamping = 0.35
impressionCap = 2.0
svdImpressionWeight = 0.0629
foldImpressionWeight = 0.04
defaultFoldBlend = 0.65

# Deep architecture and evaluation thresholds
deepHiddenDimensions = 128
targetAccuracyThreshold = 0.93
targetRocAucThreshold = 0.90
defaultRandomSeed = 42
defaultTrainSplitRatio = 0.80
defaultIntraSlateTemperature = 3.8
