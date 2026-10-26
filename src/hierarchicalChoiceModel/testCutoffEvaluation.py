import time
import numpy as np
from sklearn.metrics import roc_auc_score as rocAucScore
from collections import defaultdict
import pandas as pd

def evaluateCutoffSplits():
    print("=================================================================")
    print("Evaluating Model Pipeline on Temporal Cutoff Split (Day 5)")
    print("Simulating Evaluation Setup: First Event Per User After Cutoff")
    print("=================================================================")
    startTime = time.time()
    
    trainData = np.load("data/train.npz")
    allLabels = trainData["r_click"].reshape(-1, 10)
    allCandidates = trainData["r_item"].reshape(-1, 10)
    userEvents = trainData["e_user"]
    eventTimestamps = trainData["e_ts"]
    
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (eventTimestamps - baseTimestamp) // secondsInDay
    
    cutoffDay = 5
    fitIndices = np.flatnonzero(days < cutoffDay)
    testIndices = np.flatnonzero(days >= cutoffDay)
    
    # First event per user at or after cutoff (exact competition setup)
    testUsers = userEvents[testIndices]
    uniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    firstEventIndices = testIndices[np.sort(firstIndices)]
    
    print(f"Total training events: {len(userEvents):,}")
    print(f"Fit window (Days 0-4): {len(fitIndices):,} events")
    print(f"Test window (Days 5-6, all events): {len(testIndices):,} events")
    print(f"Test window (first event per user): {len(firstEventIndices):,} events")
    
    # Extract sequential transitions strictly from fit window (no leakage)
    historyLengths = trainData["e_hlen"]
    historyItems = trainData["e_hitem"]
    
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    trans3 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for eventIndex in fitIndices:
        length = historyLengths[eventIndex]
        if length >= 2:
            seq = historyItems[eventIndex, :length]
            for itemA, itemB in zip(seq[:-1], seq[1:]):
                trans1[(itemA, itemB)] += 1
                itemOutDegrees[itemA] += 1
            if length >= 3:
                for itemA, itemC in zip(seq[:-2], seq[2:]):
                    trans2[(itemA, itemC)] += 1
            if length >= 4:
                for itemA, itemD in zip(seq[:-3], seq[3:]):
                    trans3[(itemA, itemD)] += 1
                    
    print(f"Fit-window transitions extracted: {len(trans1):,} 1-step, {len(trans2):,} 2-step")
    
    # Load fold predictions or compute base popularity/Markov scores on test set
    alpha = 5.0
    decayGamma = 0.90
    maxLookback = 20
    
    def scoreEvents(indices):
        numEvents = len(indices)
        scores = np.zeros((numEvents, 10), dtype=np.float32)
        
        for k, idx in enumerate(indices):
            length = historyLengths[idx]
            if length > 0:
                mask = historyItems[idx] >= 0
                hist = historyItems[idx][mask]
                inHistory = np.isin(allCandidates[idx], hist)
                
                for lookback in range(min(maxLookback, length)):
                    histItem = historyItems[idx, length - 1 - lookback]
                    outDegree = itemOutDegrees[histItem]
                    denominator = float(outDegree) + alpha
                    weight = decayGamma ** lookback
                    
                    for c in range(10):
                        cand = allCandidates[idx, c]
                        # Repeat click boost
                        if inHistory[c]:
                            scores[k, c] += 0.30 * weight
                        else:
                            c1 = trans1.get((histItem, cand), 0)
                            c2 = trans2.get((histItem, cand), 0)
                            c3 = trans3.get((histItem, cand), 0)
                            if c1 > 0 or c2 > 0 or c3 > 0:
                                score = weight * ((float(c1) + 0.6 * float(c2) + 0.3 * float(c3)) / denominator)
                                scores[k, c] += score
        return scores
        
    print("\nScoring First-Event-Per-User test set...")
    firstScores = scoreEvents(firstEventIndices)
    firstLabels = allLabels[firstEventIndices].ravel()
    firstPreds = firstScores.ravel()
    
    firstAuc = rocAucScore(firstLabels, firstPreds)
    print(f"First-Event-Per-User Cutoff ROC AUC: {firstAuc:.6f}")
    
    print("\nScoring All-Events test set (Days 5-6)...")
    allScores = scoreEvents(testIndices)
    allTestLabels = allLabels[testIndices].ravel()
    allTestPreds = allScores.ravel()
    
    allAuc = rocAucScore(allTestLabels, allTestPreds)
    print(f"All-Events After Cutoff ROC AUC: {allAuc:.6f}")
    
    # Also evaluate threshold cut-offs on probability predictions
    print("\n=================================================================")
    print("Evaluating Submission Probability Threshold Cut-Off Analysis")
    print("=================================================================")
    submissionPath = "src/hierarchicalChoiceModel/submission.csv"
    subDf = pd.read_csv(submissionPath)
    probs = subDf["predicted_probability"].values
    
    print(f"Submission total rows: {len(probs):,}")
    print(f"Mean probability: {probs.mean():.6f}")
    print(f"Median probability: {np.median(probs):.6f}")
    print(f"Min: {probs.min():.6f}, Max: {probs.max():.6f}")
    
    for cutoff in [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        aboveCount = int(np.sum(probs >= cutoff))
        pct = aboveCount / len(probs) * 100.0
        print(f"  Probability Cut-off >= {cutoff:.2f}: {aboveCount:,} rows ({pct:.2f}%)")

if __name__ == "__main__":
    evaluateCutoffSplits()
