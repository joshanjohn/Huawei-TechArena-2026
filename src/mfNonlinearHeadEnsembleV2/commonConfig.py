import os
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

baseTimestamp = 1737331200
secondsPerDay = 86400
totalUsers = 54457
totalItems = 50000

trainDataPath = os.path.join(os.path.dirname(__file__), "train.npz")
evalDataPath = os.path.join(os.path.dirname(__file__), "eval.npz")

trainDict = dict(np.load(trainDataPath))
evalDict = dict(np.load(evalDataPath))

candidateItems = trainDict["r_item"].reshape(-1, 10)
clickLabels = trainDict["r_click"].reshape(-1, 10)
eventDays = (trainDict["e_ts"] - baseTimestamp) // secondsPerDay


def fetchAllClicks():
    def extractUserClicks(dataset):
        userSequence = np.repeat(dataset["e_user"], 20)
        itemSequence = dataset["e_hitem"].ravel()
        timestampSequence = dataset["e_hts"].ravel()
        validMask = itemSequence >= 0
        return np.stack([userSequence[validMask], itemSequence[validMask], timestampSequence[validMask]], 1)

    combinedClicks = np.concatenate([extractUserClicks(trainDict), extractUserClicks(evalDict)])
    return np.unique(combinedClicks, axis=0)


def splitEventsByDay(cutoffDay):
    fitIndices = np.flatnonzero(eventDays < cutoffDay)
    testIndices = np.flatnonzero(eventDays >= cutoffDay)
    _, firstOccurrence = np.unique(trainDict["e_user"][testIndices], return_index=True)
    firstEventIndices = testIndices[np.sort(firstOccurrence)]
    return fitIndices, testIndices, firstEventIndices


def computeRocAuc(labels, predictions):
    return float(roc_auc_score(labels.ravel(), predictions.ravel()))


def computeSlateMetrics(labels, predictions):
    binaryLabels = labels.reshape(-1, 10)
    scores = predictions.reshape(-1, 10)
    hasClick = binaryLabels.sum(axis=1) > 0
    if not np.any(hasClick):
        return {"auc": computeRocAuc(labels, predictions), "top1": 0.0, "top3": 0.0, "top5": 0.0, "mrr": 0.0}

    filteredLabels = binaryLabels[hasClick]
    filteredScores = scores[hasClick]
    trueClickIndices = filteredLabels.argmax(axis=1)
    rankedCandidateIndices = np.argsort(-filteredScores, axis=1)

    rankMatches = (rankedCandidateIndices == trueClickIndices[:, None])
    reciprocalRanks = 1.0 / (np.where(rankMatches)[1] + 1.0)
    mrrValue = float(np.mean(reciprocalRanks))

    top1Accuracy = float(np.mean(rankedCandidateIndices[:, 0] == trueClickIndices))
    top2Accuracy = float(np.mean(np.any(rankedCandidateIndices[:, :2] == trueClickIndices[:, None], axis=1)))
    top3Accuracy = float(np.mean(np.any(rankedCandidateIndices[:, :3] == trueClickIndices[:, None], axis=1)))
    top4Accuracy = float(np.mean(np.any(rankedCandidateIndices[:, :4] == trueClickIndices[:, None], axis=1)))
    top5Accuracy = float(np.mean(np.any(rankedCandidateIndices[:, :5] == trueClickIndices[:, None], axis=1)))

    return {
        "auc": computeRocAuc(labels, predictions),
        "top1": top1Accuracy,
        "top2": top2Accuracy,
        "top3": top3Accuracy,
        "top4": top4Accuracy,
        "top5": top5Accuracy,
        "mrr": mrrValue,
    }
