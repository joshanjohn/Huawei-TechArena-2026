import time
import numpy as np
import torch

def extractTargetAttentionFeatures(candidates, historyItems, itemEmbeddings):
    """
    Computes dynamic candidate-to-history attention vectors:
    1. Maximum cosine similarity to any item in user history (maxSimilarity)
    2. Top-3 mean cosine similarity (top3Similarity)
    3. Similarity to the most recent clicked item (recentSimilarity)
    4. Mean similarity across all clicked items in history (meanSimilarity)
    """
    numEvents = len(candidates)
    normalizedVectors = itemEmbeddings / (np.linalg.norm(itemEmbeddings, axis=1, keepdims=True) + 1e-9)
    mask = historyItems >= 0
    
    maxSim = np.zeros((numEvents, 10), dtype=np.float32)
    top3Sim = np.zeros((numEvents, 10), dtype=np.float32)
    recSim = np.zeros((numEvents, 10), dtype=np.float32)
    meanSim = np.zeros((numEvents, 10), dtype=np.float32)
    
    for i in range(numEvents):
        if mask[i].any():
            hVecs = normalizedVectors[historyItems[i, mask[i]]]
            cVecs = normalizedVectors[candidates[i]]
            sims = cVecs @ hVecs.T
            maxSim[i] = sims.max(axis=1)
            meanSim[i] = sims.mean(axis=1)
            recSim[i] = sims[:, -1]
            if sims.shape[1] >= 3:
                top3Sim[i] = np.partition(sims, -3, axis=1)[:, -3:].mean(axis=1)
            else:
                top3Sim[i] = sims.mean(axis=1)
                
    return maxSim, top3Sim, recSim, meanSim

def extractSlateContextFeatures(candidateScores):
    """
    Computes competitive slate-level contextual features:
    1. Margin below slate maximum: score - max(slate)
    2. Relative rank within 10-candidate slate: [0, 9]
    3. Margin over 2nd best item in slate
    4. Intra-slate softmax probability distribution
    """
    maxScores = candidateScores.max(axis=1, keepdims=True)
    marginBelowMax = candidateScores - maxScores
    
    # Negative argsort gives ranking (0 = highest score in slate)
    ranks = (-candidateScores).argsort(axis=1).argsort(axis=1).astype(np.float32)
    
    sortedScores = np.sort(candidateScores, axis=1)
    secondBest = sortedScores[:, -2:-1]
    marginOverSecond = candidateScores - secondBest
    
    # Slate softmax
    expScores = np.exp(candidateScores - maxScores)
    slateSoftmax = expScores / expScores.sum(axis=1, keepdims=True)
    
    return marginBelowMax, ranks, marginOverSecond, slateSoftmax

def extractRepeatAndRecencyFeatures(candidates, historyItems, historyTimestamps, eventTimestamps):
    """
    Computes repeat interaction and temporal recency features:
    1. isRepeat: binary flag whether candidate exists in history
    2. repeatCount: number of times candidate appears in history
    3. timeSinceLastItemClick: log seconds since user clicked this specific item
    4. timeSinceAnyLastClick: log seconds since user clicked any item
    """
    numEvents = len(candidates)
    mask = historyItems >= 0
    
    isRepeat = np.zeros((numEvents, 10), dtype=np.float32)
    repeatCount = np.zeros((numEvents, 10), dtype=np.float32)
    timeSinceItem = np.full((numEvents, 10), 20.0, dtype=np.float32)
    timeSinceAny = np.full(numEvents, 20.0, dtype=np.float32)
    
    for i in range(numEvents):
        length = int(np.sum(mask[i]))
        if length > 0:
            hist = historyItems[i, :length]
            hTimestamps = historyTimestamps[i, :length]
            currentTs = eventTimestamps[i]
            timeSinceAny[i] = np.log1p(max(0.0, float(currentTs - hTimestamps[-1])))
            
            for c in range(10):
                cand = candidates[i, c]
                matches = np.where(hist == cand)[0]
                if len(matches) > 0:
                    isRepeat[i, c] = 1.0
                    repeatCount[i, c] = float(len(matches))
                    lastClickTs = hTimestamps[matches[-1]]
                    timeSinceItem[i, c] = np.log1p(max(0.0, float(currentTs - lastClickTs)))
                    
    return isRepeat, repeatCount, timeSinceItem, timeSinceAny
