import time
import numpy as np
import scipy.sparse as sp
from collections import defaultdict
from commonConfig import (
    trainDict,
    evalDict,
    totalEvalEvents,
    candidateItems,
    totalUniqueItems,
)

def buildMarkovTransitionMatrix():
    print("Building sequential Markov transition counts from user histories...")
    startTime = time.time()
    
    transitionCounts = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    # Ingest transitions from training histories
    trainHistoryLengths = trainDict["e_hlen"]
    trainHistoryItems = trainDict["e_hitem"]
    
    for e in range(len(trainHistoryLengths)):
        length = trainHistoryLengths[e]
        if length >= 2:
            seq = trainHistoryItems[e, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                transitionCounts[(a, b)] += 1
                itemOutDegrees[a] += 1
                
    # Also ingest transitions from evaluation histories (past warm-up clicks are unlabelled)
    evalHistoryLengths = evalDict["e_hlen"]
    evalHistoryItems = evalDict["e_hitem"]
    
    for e in range(len(evalHistoryLengths)):
        length = evalHistoryLengths[e]
        if length >= 2:
            seq = evalHistoryItems[e, :length]
            for a, b in zip(seq[:-1], seq[1:]):
                transitionCounts[(a, b)] += 1
                itemOutDegrees[a] += 1
                
    print(f"  -> Extracted {len(transitionCounts):,} unique Markov transitions in {time.time() - startTime:.2f}s")
    return transitionCounts, itemOutDegrees

def computeEvaluationMarkovProbabilities(transitionCounts, itemOutDegrees, smoothingAlpha=5.0):
    print("Computing multi hop decayed transition probabilities for evaluation candidates...")
    startTime = time.time()
    
    evalHistoryLengths = evalDict["e_hlen"]
    evalHistoryItems = evalDict["e_hitem"]
    evalCandidates = evalDict["r_item"].reshape(-1, 10)
    
    numEvents = len(evalHistoryLengths)
    markovScores = np.zeros((numEvents, 10), dtype=np.float32)
    weights = [1.0, 0.6, 0.36] # Exponential recency decay
    
    for e in range(numEvents):
        length = evalHistoryLengths[e]
        if length > 0:
            for lookback in range(min(3, length)):
                histItem = evalHistoryItems[e, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + smoothingAlpha
                decayWeight = weights[lookback]
                
                for c in range(10):
                    cand = evalCandidates[e, c]
                    count = transitionCounts.get((histItem, cand), 0)
                    if count > 0:
                        markovScores[e, c] += decayWeight * (float(count) / denominator)
                        
    flatScores = markovScores.ravel()
    activeCount = int(np.sum(flatScores > 0))
    print(f"  -> {activeCount:,} evaluation candidates have non-zero Markov transitions ({activeCount / len(flatScores) * 100:.2f}%)")
    print(f"  -> Markov transition score range: [{flatScores.min():.6f}, {flatScores.max():.6f}], mean={flatScores.mean():.6f}")
    print(f"  -> Finished in {time.time() - startTime:.2f}s")
    return flatScores
