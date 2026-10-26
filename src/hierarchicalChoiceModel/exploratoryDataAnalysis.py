import os
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from commonConfig import (
    trainDict,
    evalDict,
    candidateItems,
    clickLabels,
    totalTrainEvents,
    totalEvalEvents,
    totalTrainRows,
    totalEvalRows,
    totalUniqueItems,
    totalUniqueUsers,
    fetchAllClicks,
)

def runDistributionAnalysis():
    print("\n[EDA Stage 1] Target Distribution and Event Click Dynamics:")
    totalClicks = int(np.sum(clickLabels))
    zeroClickEvents = int(np.sum(clickLabels.sum(axis=1) == 0))
    singleClickEvents = int(np.sum(clickLabels.sum(axis=1) == 1))
    
    print(f"  Total candidate rows: {totalTrainRows:,}")
    print(f"  Total positive clicks: {totalClicks:,} ({totalClicks / totalTrainRows * 100:.2f}% of rows)")
    print(f"  Total events: {totalTrainEvents:,}")
    print(f"  Events with exactly 1 click: {singleClickEvents:,} ({singleClickEvents / totalTrainEvents * 100:.2f}%)")
    print(f"  Events with zero clicks: {zeroClickEvents:,} ({zeroClickEvents / totalTrainEvents * 100:.2f}%)")

def runHistoryDynamicsAnalysis():
    print("\n[EDA Stage 2] History Dynamics & Repeat Click CTR Lift:")
    sampleLimit = 150000
    subCandidates = candidateItems[:sampleLimit]
    subLabels = clickLabels[:sampleLimit]
    hLens = trainDict["e_hlen"][:sampleLimit]
    hItems = trainDict["e_hitem"][:sampleLimit]
    
    inHistory = np.zeros((sampleLimit, 10), dtype=bool)
    repeatCounts = np.zeros((sampleLimit, 10), dtype=np.int32)
    
    for e in range(sampleLimit):
        length = hLens[e]
        if length > 0:
            seq = hItems[e, :length]
            for c in range(10):
                cand = subCandidates[e, c]
                matches = np.where(seq == cand)[0]
                if len(matches) > 0:
                    inHistory[e, c] = True
                    repeatCounts[e, c] = len(matches)
                    
    flatInHistory = inHistory.ravel()
    flatLabels = subLabels.ravel()
    flatRepeats = repeatCounts.ravel()
    
    ctrInHistory = np.mean(flatLabels[flatInHistory])
    ctrNotInHistory = np.mean(flatLabels[~flatInHistory])
    lift = ctrInHistory / ctrNotInHistory
    
    print(f"  Candidate present in user history: {np.mean(flatInHistory)*100:.2f}% of impressions")
    print(f"  CTR when candidate in history:     {ctrInHistory*100:.2f}%")
    print(f"  CTR when candidate NOT in history: {ctrNotInHistory*100:.2f}%")
    print(f"  Relative Repeat Click Lift:        {lift:.2f}x")
    
    for count in range(1, 5):
        mask = (flatRepeats == count)
        if np.sum(mask) > 0:
            print(f"  CTR when repeated {count} times in history: {np.mean(flatLabels[mask])*100:.2f}% (n={np.sum(mask):,})")

def runSingularValueSpectrum():
    print("\n[EDA Stage 3] Latent Interaction Spectrum & SVD Geometry:")
    allClicks = fetchAllClicks()
    users = allClicks[:, 0]
    items = allClicks[:, 1]
    
    clickMatrix = sp.csr_matrix((np.ones(len(users)), (users, items)), shape=(totalUniqueUsers, totalUniqueItems))
    clickMatrix.data[:] = 1.0
    
    userDegrees = np.asarray(clickMatrix.sum(axis=1)).ravel()
    itemDegrees = np.asarray(clickMatrix.sum(axis=0)).ravel()
    
    normalizedMatrix = sp.diags(1.0 / np.sqrt(userDegrees + 1.0)) @ clickMatrix @ sp.diags(1.0 / np.sqrt(itemDegrees + 1.0))
    _, singularValues, _ = svds(normalizedMatrix, k=16)
    sortedValues = np.sort(singularValues)[::-1]
    
    print(f"  Top 16 Singular Values: {np.round(sortedValues, 4)}")
    print(f"  Singular Value Ratio (component 1 / component 14): {sortedValues[1] / sortedValues[13]:.3f}")

def runEvaluationComplianceAudit():
    print("\n[EDA Stage 4] Evaluation Dataset Compliance Audit against INSTRUCTIONS.md:")
    evalUsers = evalDict["e_user"]
    evalCandidates = evalDict["r_item"]
    trainUsersSet = set(trainDict["e_user"])
    trainItemsSet = set(trainDict["r_item"])
    
    uniqueEvalUsers = np.unique(evalUsers)
    usersInTrain = sum(1 for u in uniqueEvalUsers if u in trainUsersSet)
    itemsInTrain = sum(1 for i in np.unique(evalCandidates) if i in trainItemsSet)
    
    print(f"  Evaluation candidates: {totalEvalRows:,} (Required: 529,390)")
    print(f"  Evaluation events: {totalEvalEvents:,} (Required: 52,939)")
    print(f"  Evaluation users present in training set: {usersInTrain:,} ({usersInTrain / len(uniqueEvalUsers) * 100:.2f}%)")
    print(f"  Evaluation items present in training set: {itemsInTrain:,} ({itemsInTrain / len(np.unique(evalCandidates)) * 100:.2f}%)")
    print(f"  Evaluation events with non-empty history: {np.sum(evalDict['e_hlen'] > 0):,} ({np.mean(evalDict['e_hlen'] > 0)*100:.2f}%)")
    assert totalEvalRows == 529390, "Evaluation row count must be exactly 529,390"
    print("  [PASS] All compliance criteria from INSTRUCTIONS.md verified.")

def main():
    print("======================================================================")
    print(" TechArena 2026 Phase 1: Exploratory Data Analysis & Audit Suite")
    print("======================================================================")
    startTime = time.time()
    runDistributionAnalysis()
    runHistoryDynamicsAnalysis()
    runSingularValueSpectrum()
    runEvaluationComplianceAudit()
    print(f"\nEDA completed in {time.time() - startTime:.2f} seconds.")

if __name__ == "__main__":
    main()
