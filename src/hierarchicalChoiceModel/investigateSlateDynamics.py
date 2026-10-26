import time
import numpy as np
from sklearn.metrics import roc_auc_score as rocAucScore

def investigateSlateDynamics():
    print("=================================================================")
    print("Investigating Slate Position Bias and Event Choice Dynamics")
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
    
    numEvents = len(userEvents)
    print(f"Total events: {numEvents:,}")
    
    # 1. Position Bias within the 10-candidate slate
    positionClicks = allLabels.sum(axis=0)
    positionTotals = np.full(10, numEvents)
    positionCtrs = positionClicks / positionTotals
    print("\nPosition CTRs across 10-candidate slate:")
    for pos in range(10):
        print(f"  Position {pos}: {positionClicks[pos]:,} clicks ({positionCtrs[pos] * 100:.3f}%)")
        
    # 2. Zero-click events (No-choice events)
    eventClickCounts = allLabels.sum(axis=1)
    zeroClickEvents = np.sum(eventClickCounts == 0)
    oneClickEvents = np.sum(eventClickCounts == 1)
    print(f"\nZero-click events: {zeroClickEvents:,} ({zeroClickEvents / numEvents * 100:.2f}%)")
    print(f"One-click events: {oneClickEvents:,} ({oneClickEvents / numEvents * 100:.2f}%)")
    
    # 3. Temporal Cutoff Split (Day 5) Setup
    cutoffDay = 5
    fitIndices = np.flatnonzero(days < cutoffDay)
    testIndices = np.flatnonzero(days >= cutoffDay)
    testUsers = userEvents[testIndices]
    uniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    firstEventIndices = testIndices[np.sort(firstIndices)]
    
    print(f"\nTemporal Cutoff Benchmark (Day {cutoffDay}):")
    print(f"  Fit events: {len(fitIndices):,}")
    print(f"  Test events (first per user): {len(firstEventIndices):,}")

if __name__ == "__main__":
    investigateSlateDynamics()
