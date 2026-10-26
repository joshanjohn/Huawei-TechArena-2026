import os
import pickle
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

projectRoot = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
dataDirectory = os.path.join(projectRoot, "data")

trainNpzPath = os.path.join(dataDirectory, "train.npz")
evalNpzPath = os.path.join(dataDirectory, "eval.npz")
trainVocabPath = os.path.join(dataDirectory, "train.vocab.pkl")
evalRowIdsPath = os.path.join(dataDirectory, "eval.rowids.txt")
evaluationCsvPath = os.path.join(dataDirectory, "evaluation.csv")

baseTimestamp = 1737331200
secondsPerDay = 86400

totalUniqueUsers = 54457
totalUniqueItems = 50000

print(f"Loading cached binary archives from {dataDirectory}...")
trainDict = dict(np.load(trainNpzPath))
evalDict = dict(np.load(evalNpzPath))

totalTrainEvents = len(trainDict["e_user"])
totalEvalEvents = len(evalDict["e_user"])
totalTrainRows = len(trainDict["r_item"])
totalEvalRows = len(evalDict["r_item"])

candidateItems = trainDict["r_item"].reshape(-1, 10)
clickLabels = trainDict["r_click"].reshape(-1, 10)
eventTimestamps = trainDict["e_ts"]
eventDays = (eventTimestamps - baseTimestamp) // secondsPerDay

def fetchAllClicks():
    def extractClicks(sourceDict):
        users = np.repeat(sourceDict["e_user"], 20)
        items = sourceDict["e_hitem"].ravel()
        timestamps = sourceDict["e_hts"].ravel()
        validMask = (items >= 0)
        return np.stack([users[validMask], items[validMask], timestamps[validMask]], axis=1)

    trainClicks = extractClicks(trainDict)
    evalClicks = extractClicks(evalDict)
    combinedClicks = np.concatenate([trainClicks, evalClicks], axis=0)
    uniqueClicks = np.unique(combinedClicks, axis=0)
    return uniqueClicks

def computeChronologicalSplit(cutoffDay):
    fitEventIndices = np.flatnonzero(eventDays < cutoffDay)
    heldOutEventIndices = np.flatnonzero(eventDays >= cutoffDay)
    heldOutUsers = trainDict["e_user"][heldOutEventIndices]
    _, firstOccurrenceIndices = np.unique(heldOutUsers, return_index=True)
    firstEventIndices = heldOutEventIndices[np.sort(firstOccurrenceIndices)]
    return fitEventIndices, heldOutEventIndices, firstEventIndices

def computePooledMetrics(trueLabels, predictedProbabilities):
    flatLabels = trueLabels.ravel()
    flatPredictions = predictedProbabilities.ravel()
    pooledAuc = float(roc_auc_score(flatLabels, flatPredictions))
    meanPredicted = float(np.mean(flatPredictions))
    return {
        "pooledAuc": pooledAuc,
        "meanProbability": meanPredicted,
    }
