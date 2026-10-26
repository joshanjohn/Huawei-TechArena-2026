import time
import numpy as np
from collections import defaultdict

def runComprehensiveDatasetAnalysis():
    """
    Comprehensive exploratory data analysis on train and evaluation datasets.
    Extracts slate dynamics, temporal distributions, history lengths,
    repeat click rates, and item co-occurrence graphs.
    """
    print("=================================================================")
    print("Senior ML Recommendation Engineer: Comprehensive Dataset Analysis")
    print("=================================================================")
    startTime = time.time()
    
    trainData = np.load("data/train.npz")
    evalData = np.load("data/eval.npz")
    
    trainEvents = trainData["e_user"]
    trainCandidates = trainData["r_item"].reshape(-1, 10)
    trainLabels = trainData["r_click"].reshape(-1, 10)
    trainTimestamps = trainData["e_ts"]
    trainHistoryLengths = trainData["e_hlen"]
    trainHistoryItems = trainData["e_hitem"]
    trainHistoryTimestamps = trainData["e_hts"]
    
    evalEvents = evalData["e_user"]
    evalCandidates = evalData["r_item"].reshape(-1, 10)
    evalHistoryLengths = evalData["e_hlen"]
    evalHistoryItems = evalData["e_hitem"]
    
    numTrainEvents = len(trainEvents)
    numEvalEvents = len(evalEvents)
    
    print(f"Total training events:   {numTrainEvents:,} ({numTrainEvents * 10:,} rows)")
    print(f"Total evaluation events: {numEvalEvents:,} ({numEvalEvents * 10:,} rows)")
    
    # 1. User and Item Coverage
    uniqueTrainUsers = set(trainEvents)
    uniqueEvalUsers = set(evalEvents)
    newEvalUsers = uniqueEvalUsers - uniqueTrainUsers
    
    uniqueTrainItems = set(trainCandidates.ravel())
    uniqueEvalItems = set(evalCandidates.ravel())
    newEvalItems = uniqueEvalItems - uniqueTrainItems
    
    print(f"\nUser Statistics:")
    print(f"  Unique users in train: {len(uniqueTrainUsers):,}")
    print(f"  Unique users in eval:  {len(uniqueEvalUsers):,}")
    print(f"  Unseen users in eval:  {len(newEvalUsers):,} ({len(newEvalUsers) / len(uniqueEvalUsers) * 100:.2f}%)")
    
    print(f"\nItem Statistics:")
    print(f"  Unique items in train: {len(uniqueTrainItems):,}")
    print(f"  Unique items in eval:  {len(uniqueEvalItems):,}")
    print(f"  Unseen items in eval:  {len(newEvalItems):,} ({len(newEvalItems) / len(uniqueEvalItems) * 100:.2f}%)")
    
    # 2. Click Frequency & Event Outcome Distribution
    eventClicks = trainLabels.sum(axis=1)
    zeroClickCount = int(np.sum(eventClicks == 0))
    oneClickCount = int(np.sum(eventClicks == 1))
    multiClickCount = int(np.sum(eventClicks > 1))
    
    print(f"\nSlate Choice Outcome Distribution:")
    print(f"  Zero-click events (Null choice): {zeroClickCount:,} ({zeroClickCount / numTrainEvents * 100:.2f}%)")
    print(f"  Single-click events:             {oneClickCount:,} ({oneClickCount / numTrainEvents * 100:.2f}%)")
    print(f"  Multi-click events:              {multiClickCount:,} ({multiClickCount / numTrainEvents * 100:.2f}%)")
    print(f"  Global training CTR:             {trainLabels.mean() * 100:.3f}%")
    
    # 3. History Length Analysis
    print(f"\nUser Click History Characteristics:")
    print(f"  Train mean history length: {trainHistoryLengths.mean():.2f} (std: {trainHistoryLengths.std():.2f})")
    print(f"  Eval mean history length:  {evalHistoryLengths.mean():.2f} (std: {evalHistoryLengths.std():.2f})")
    print(f"  Empty history train events: {int(np.sum(trainHistoryLengths == 0)):,} ({np.mean(trainHistoryLengths == 0) * 100:.2f}%)")
    print(f"  Empty history eval events:  {int(np.sum(evalHistoryLengths == 0)):,} ({np.mean(evalHistoryLengths == 0) * 100:.2f}%)")
    
    # 4. Repeat Click Dynamics (Strongest empirical signal)
    historyMask = trainHistoryItems >= 0
    inHistory = ((trainCandidates[:, :, None] == np.where(historyMask, trainHistoryItems, -1)[:, None, :]).sum(2) > 0)
    
    repeatCandidatesCount = int(np.sum(inHistory))
    repeatClicksCount = int(np.sum(trainLabels[inHistory]))
    repeatCtr = repeatClicksCount / repeatCandidatesCount if repeatCandidatesCount > 0 else 0.0
    
    nonRepeatCandidatesCount = int(np.sum(~inHistory))
    nonRepeatClicksCount = int(np.sum(trainLabels[~inHistory]))
    nonRepeatCtr = nonRepeatClicksCount / nonRepeatCandidatesCount if nonRepeatCandidatesCount > 0 else 0.0
    
    print(f"\nRepeat Interaction Dynamics:")
    print(f"  Repeat candidate rows:     {repeatCandidatesCount:,} ({repeatCandidatesCount / (numTrainEvents * 10) * 100:.2f}%)")
    print(f"  Repeat candidate CTR:      {repeatCtr * 100:.2f}% (CTR lift: {repeatCtr / nonRepeatCtr:.2f}x)")
    print(f"  Non-repeat candidate rows: {nonRepeatCandidatesCount:,} ({nonRepeatCandidatesCount / (numTrainEvents * 10) * 100:.2f}%)")
    print(f"  Non-repeat candidate CTR:  {nonRepeatCtr * 100:.2f}%")
    
    # 5. Temporal Span
    baseTimestamp = 1737331200
    secondsInDay = 86400
    trainDays = (trainTimestamps - baseTimestamp) // secondsInDay
    print(f"\nTemporal Timeline:")
    print(f"  Train days span: Days {trainDays.min()} to {trainDays.max()} ({len(np.unique(trainDays))} days)")
    for d in range(int(trainDays.max()) + 1):
        dayEventCount = int(np.sum(trainDays == d))
        print(f"    Day {d}: {dayEventCount:,} events ({dayEventCount / numTrainEvents * 100:.2f}%)")
        
    print(f"\nAnalysis completed successfully in {time.time() - startTime:.2f} seconds.")

if __name__ == "__main__":
    runComprehensiveDatasetAnalysis()
