import os
import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

def analyzeTargetDistribution(labels, eventIndices):
    totalRows = len(labels)
    totalClicks = int(np.sum(labels))
    totalEvents = int(eventIndices.max() + 1)
    
    print(f"Total rows: {totalRows}")
    print(f"Total clicks: {totalClicks} ({totalClicks / totalRows * 100:.2f}% of rows)")
    print(f"Total events: {totalEvents}")
    print(f"Events with 1 click: {totalClicks} ({totalClicks / totalEvents * 100:.2f}%)")
    print(f"Events with 0 clicks: {totalEvents - totalClicks} ({(totalEvents - totalClicks) / totalEvents * 100:.2f}%)")

def analyzeHistoryPatterns(candidateItems, labels, eventIndices, historyLengths, historyItems, historyTimestamps, eventTimestamps):
    print("\nAnalyzing History Dynamics...")
    sampleCount = 200000
    subMask = (eventIndices < sampleCount)
    subItems = candidateItems[subMask]
    subLabels = labels[subMask]
    subEvts = eventIndices[subMask]

    inHist = np.zeros(len(subLabels), dtype=bool)
    repeatCount = np.zeros(len(subLabels), dtype=np.int32)
    recencySteps = np.full(len(subLabels), -1, dtype=np.int32)
    elapsedSeconds = np.full(len(subLabels), -1.0, dtype=np.float32)

    for i in range(len(subLabels)):
        evt = subEvts[i]
        cand = subItems[i]
        hLen = historyLengths[evt]
        if hLen > 0:
            hSeq = historyItems[evt, :hLen]
            matches = np.where(hSeq == cand)[0]
            if len(matches) > 0:
                inHist[i] = True
                repeatCount[i] = len(matches)
                lastMatchPos = matches[-1]
                recencySteps[i] = hLen - 1 - lastMatchPos
                lastClickTime = historyTimestamps[evt, lastMatchPos]
                elapsedSeconds[i] = max(0.0, float(eventTimestamps[evt] - lastClickTime))

    print(f"Candidate present in history: {np.mean(inHist)*100:.2f}%")
    print(f"  -> CTR when candidate in history: {np.mean(subLabels[inHist])*100:.2f}%")
    print(f"  -> CTR when candidate NOT in history: {np.mean(subLabels[~inHist])*100:.2f}%")
    
    for r in range(5):
        mask = (recencySteps == r)
        if np.sum(mask) > 0:
            print(f"  -> Recency {r} steps ago: n={np.sum(mask)}, CTR={np.mean(subLabels[mask])*100:.2f}%")
            
    for c in range(1, 6):
        mask = (repeatCount == c)
        if np.sum(mask) > 0:
            print(f"  -> Repeated {c} times in history: n={np.sum(mask)}, CTR={np.mean(subLabels[mask])*100:.2f}%")

def analyzeItemAndUserPopularity(candidateItems, labels, totalItems):
    print("\nAnalyzing Item Frequency and Prior CTR...")
    itemImpressions = np.bincount(candidateItems, minlength=totalItems)
    clickedItems = candidateItems[labels == 1]
    itemClicks = np.bincount(clickedItems, minlength=totalItems)
    
    priorMeanCtr = float(np.sum(itemClicks)) / float(np.sum(itemImpressions))
    smoothingFactor = 20.0
    smoothedItemCtr = (itemClicks + smoothingFactor * priorMeanCtr) / (itemImpressions + smoothingFactor)
    
    print(f"Item impression range: [{np.min(itemImpressions)}, {np.max(itemImpressions)}], median={np.median(itemImpressions):.0f}")
    print(f"Smoothed Item CTR range: [{np.min(smoothedItemCtr):.4f}, {np.max(smoothedItemCtr):.4f}], mean={priorMeanCtr:.4f}")
    return smoothedItemCtr

def main():
    print("======================================================================")
    print(" TechArena 2026 Phase 1: Comprehensive Tabular CTR EDA")
    print("======================================================================")
    
    dataPath = "data/train.npz"
    if not os.path.exists(dataPath):
        print(f"Error: {dataPath} not found.")
        return
        
    print(f"Loading {dataPath}...")
    trainData = np.load(dataPath)
    candidateItems = trainData["r_item"]
    labels = trainData["r_click"]
    eventIndices = trainData["r_evt"]
    eventUsers = trainData["e_user"]
    eventTimestamps = trainData["e_ts"]
    historyLengths = trainData["e_hlen"]
    historyItems = trainData["e_hitem"]
    historyTimestamps = trainData["e_hts"]
    
    totalItems = 50000
    totalUsers = 53003
    
    analyzeTargetDistribution(labels, eventIndices)
    analyzeHistoryPatterns(candidateItems, labels, eventIndices, historyLengths, historyItems, historyTimestamps, eventTimestamps)
    analyzeItemAndUserPopularity(candidateItems, labels, totalItems)
    
    print("\nEDA Completed successfully.")

if __name__ == "__main__":
    main()
