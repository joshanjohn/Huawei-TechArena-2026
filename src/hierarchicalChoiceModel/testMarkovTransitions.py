import time
import numpy as np
from collections import defaultdict
from commonConfig import (
    trainDict,
)

def evaluateDecayedMarkov():
    print("Evaluating decaying Markov transitions across last 3 items...")
    
    transitionCounts = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    historyLengths = trainDict["e_hlen"]
    historyItems = trainDict["e_hitem"]
    labels = trainDict["r_click"].reshape(-1, 10)
    candidates = trainDict["r_item"].reshape(-1, 10)
    
    numTrain = len(historyLengths)
    splitPoint = int(numTrain * 0.8)
    
    for e in range(splitPoint):
        length = historyLengths[e]
        if length >= 2:
            seq = historyItems[e, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                transitionCounts[(a, b)] += 1
                itemOutDegrees[a] += 1
                
    hits, clicks = 0, 0
    totalCandidates, totalClicks = 0, 0
    weights = [1.0, 0.6, 0.36] # Exponential recency decay
    
    for e in range(splitPoint, numTrain):
        length = historyLengths[e]
        slateClicks = labels[e]
        totalCandidates += 10
        totalClicks += int(np.sum(slateClicks))
        
        for c in range(10):
            cand = candidates[e, c]
            clicked = slateClicks[c]
            hasHit = False
            for lookback in range(min(3, length)):
                histItem = historyItems[e, length - 1 - lookback]
                if (histItem, cand) in transitionCounts:
                    hasHit = True
                    break
            if hasHit:
                hits += 1
                if clicked:
                    clicks += 1
                    
    baseCtr = float(totalClicks) / float(totalCandidates)
    hitCtr = (float(clicks) / float(hits)) if hits > 0 else 0.0
    print(f"Base CTR: {baseCtr * 100:.2f}%")
    print(f"Recent (Last 3) Transition Hits: {hits:,}, CTR: {hitCtr * 100:.2f}% (Lift: {hitCtr / baseCtr:.2f}x)")

if __name__ == "__main__":
    evaluateDecayedMarkov()
