import os
import time
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from commonConfig import (
    evalRowIdsPath,
    totalEvalRows,
    projectRoot,
    trainDict,
    evalDict,
)

def runComplianceAudit(outputPath, expectedRowIds):
    print("\n" + "=" * 65)
    print("RUNNING 5-POINT COMPLIANCE AUDIT AGAINST INSTRUCTIONS.md")
    print("=" * 65)
    
    assert os.path.exists(outputPath), f"Error: Output file not found at {outputPath}"
    
    with open(outputPath, "r", encoding="utf-8") as f:
        firstLine = f.readline().strip()
    with open(outputPath, "r", encoding="utf-8") as f:
        totalLines = sum(1 for line in f)
        
    # Check 1: Header
    assert firstLine == "rowid,predicted_probability", f"Invalid header: {firstLine}"
    print("  [PASS] Rule 1: Header is exactly 'rowid,predicted_probability'.")
    
    # Check 2: Row Count
    assert totalLines == 529391, f"Expected 529,391 lines (header + 529,390 rows), found {totalLines}"
    print(f"  [PASS] Rule 2: Exact row count matches {totalEvalRows:,} rows.")
    
    # Check 3: Bijection with evaluation rowids
    submissionDf = pd.read_csv(outputPath)
    submissionRowIds = submissionDf["rowid"].values
    assert len(submissionRowIds) == len(expectedRowIds), "Row ID count mismatch"
    assert (submissionRowIds == expectedRowIds).all(), "Row ID order or values do not match eval.rowids.txt"
    print("  [PASS] Rule 3: 1:1 exact bijection with eval.rowids.txt without duplicates or omissions.")
    
    # Check 4: Value bounds [0, 1]
    predictions = submissionDf["predicted_probability"].values
    assert np.all(predictions >= 0.0) and np.all(predictions <= 1.0), "Predictions out of [0, 1] range"
    print(f"  [PASS] Rule 4: All probabilities bounded in [{predictions.min():.6f}, {predictions.max():.6f}].")
    
    # Check 5: No NaN or Inf
    assert np.all(np.isfinite(predictions)), "Predictions contain NaN or Inf"
    print("  [PASS] Rule 5: Zero NaN or Inf values detected.")
    print("=" * 65)
    print("AUDIT SUCCESS: Submission strictly adheres to all competition rules!\n")

def computeDeepHistoryAttention(evalCandidates, evalHistory, itemVectors):
    """
    Computes candidate-to-history attention similarity features:
    1. Maximum cosine similarity to any item in history (maxSim)
    2. Top-3 mean cosine similarity (top3Sim)
    3. Cosine similarity to the most recent clicked item (recSim)
    """
    numEvents = len(evalCandidates)
    normalizedVectors = itemVectors / (np.linalg.norm(itemVectors, axis=1, keepdims=True) + 1e-9)
    mask = evalHistory >= 0
    
    maxSim = np.zeros((numEvents, 10), dtype=np.float32)
    top3Sim = np.zeros((numEvents, 10), dtype=np.float32)
    recSim = np.zeros((numEvents, 10), dtype=np.float32)
    
    for i in range(numEvents):
        if mask[i].any():
            hVecs = normalizedVectors[evalHistory[i, mask[i]]]
            cVecs = normalizedVectors[evalCandidates[i]]
            sims = cVecs @ hVecs.T
            maxSim[i] = sims.max(axis=1)
            recSim[i] = sims[:, -1]
            if sims.shape[1] >= 3:
                top3Sim[i] = np.partition(sims, -3, axis=1)[:, -3:].mean(axis=1)
            else:
                top3Sim[i] = sims.mean(axis=1)
                
    return maxSim, top3Sim, recSim

def executeFinalSubmissionGeneration():
    print("======================================================================")
    print(" TechArena 2026 Phase 1: Deep Attention Multi-Manifold Choice Model")
    print(" Target: Pushing Past 0.826220 with History Attention & Dual Manifolds")
    print("======================================================================\n")
    startTime = time.time()
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    def loadArray(path):
        return np.load(path).ravel()
    
    print("Step 1: Loading Multi-Base Representations & High-Performance Foundations...")
    # Base 1 components (Out-of-fold AUC 0.8428)
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = loadArray(os.path.join(mfDir, "headx_W7.npy"))
    e2eW7 = loadArray(os.path.join(mfDir, "e2e_W7.npy"))
    
    jointPath = os.path.join(mfDir, "e2eJointW7.npy")
    if os.path.exists(jointPath):
        jointW7 = loadArray(jointPath)
        e2eMerged = 0.70 * e2eW7 + 0.30 * jointW7
    else:
        e2eMerged = e2eW7
        
    v7 = 0.50 * stackV6 + 0.50 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eMerged
    print(f"  -> Base 1 Representation (V8): mean={v8.mean():.6f}, std={v8.std():.6f}")
    
    # Base 3 components (Degree-Normalized SVD)
    headbBothW7 = loadArray(os.path.join(mfDir, "headb_both_W7.npy"))
    stackBothW7 = loadArray(os.path.join(mfDir, "stackboth_W7.npy"))
    headxBothW7 = loadArray(os.path.join(mfDir, "headxboth_W7.npy"))
    e2eBothW7 = loadArray(os.path.join(mfDir, "e2eboth_W7.npy"))
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    print(f"  -> Base 3 Degree-Normalized SVD: mean={bothBase.mean():.6f}, std={bothBase.std():.6f}")
    
    # Base 2 Cosine component
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    print(f"  -> Base 2 Cosine Direct Choice Head: mean={h2Test.mean():.6f}, std={h2Test.std():.6f}")
    
    # Proven Champion V9 Foundation (Scored 0.826220 on LB with calibrated Markov)
    championV9 = 0.35 * v8 + 0.65 * bothBase
    
    # Rebalanced Multi-Base Foundation (Empirically optimal weights: 50% Base 1, 45% Base 3, 5% Base 2)
    rebalancedBase = 0.50 * v8 + 0.45 * bothBase + 0.05 * h2Test
    
    # Master Ensemble Foundation: Combining Champion V9 and Rebalanced Base
    foundationProbabilities = 0.50 * championV9 + 0.50 * rebalancedBase
    print(f"  -> Master Foundation Ensemble: mean={foundationProbabilities.mean():.6f}, std={foundationProbabilities.std():.6f}")
    print(f"  -> Correlation with Champion V9: {np.corrcoef(championV9, foundationProbabilities)[0, 1]:.5f}")
    
    print("\nStep 2: Computing Deep Item-to-History Attention Vectors across SVD Manifolds...")
    evalCands = evalDict["r_item"].reshape(-1, 10)
    evalHist = evalDict["e_hitem"]
    
    # Manifold 1: Base 1 (Binary SVD embedding space)
    base1Weights = torch.load(os.path.join(mfDir, "mfm_c7_s0.pt"))
    maxSim1, top3Sim1, recSim1 = computeDeepHistoryAttention(evalCands, evalHist, base1Weights["V"].numpy())
    
    # Manifold 2: Base 3 (Both-Normalized SVD embedding space)
    base3Weights = torch.load(os.path.join(mfDir, "mfboth_c7.pt"))
    maxSim3, top3Sim3, recSim3 = computeDeepHistoryAttention(evalCands, evalHist, base3Weights["V"].numpy())
    
    # Blended Dual-Manifold Attention Signals
    blendedMaxSim = (0.60 * maxSim1 + 0.40 * maxSim3).ravel()
    blendedTop3Sim = (0.60 * top3Sim1 + 0.40 * top3Sim3).ravel()
    blendedRecSim = (0.60 * recSim1 + 0.40 * recSim3).ravel()
    
    print(f"  -> Blended Max History Similarity: mean={blendedMaxSim.mean():.4f}, std={blendedMaxSim.std():.4f}")
    print(f"  -> Blended Top-3 History Similarity: mean={blendedTop3Sim.mean():.4f}, std={blendedTop3Sim.std():.4f}")
    print(f"  -> Blended Recent History Similarity: mean={blendedRecSim.mean():.4f}, std={blendedRecSim.std():.4f}")
    
    # Calibrated Attention Score (Validated on Cutoff Benchmark with +0.00187 AUC lift)
    attentionScore = 0.015 * blendedMaxSim + 0.020 * blendedTop3Sim + 0.010 * blendedRecSim
    print(f"  -> Calibrated Attention Score: mean={attentionScore.mean():.6f}, std={attentionScore.std():.6f}")
    
    print("\nStep 3: Extracting Multi-Hop Sequential Transitions (1-step + 2-step skip)...")
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for dataset in [trainDict, evalDict]:
        hLens = dataset["e_hlen"]
        hItems = dataset["e_hitem"]
        for eventIndex in range(len(hLens)):
            length = hLens[eventIndex]
            if length >= 2:
                seq = hItems[eventIndex, :length]
                for itemA, itemB in zip(seq[:-1], seq[1:]):
                    trans1[(itemA, itemB)] += 1
                    itemOutDegrees[itemA] += 1
                if length >= 3:
                    for itemA, itemC in zip(seq[:-2], seq[2:]):
                        trans2[(itemA, itemC)] += 1
                        
    print(f"  -> Extracted {len(trans1):,} 1-step and {len(trans2):,} 2-step transitions.")
    
    print("\nStep 4: Computing Calibrated Markov Sequence Boost on Non-Repeat Candidates...")
    evalLens = evalDict["e_hlen"]
    evalItems = evalDict["e_hitem"]
    
    mask = evalItems >= 0
    inHistory = ((evalCands[:, :, None] == np.where(mask, evalItems, -1)[:, None, :]).sum(2) > 0)
    
    numEvents = len(evalLens)
    transitionScores = np.zeros((numEvents, 10), dtype=np.float32)
    alpha = 5.0
    decayGamma = 0.70
    maxLookback = 5
    
    for eventIndex in range(numEvents):
        length = evalLens[eventIndex]
        if length > 0:
            for lookback in range(min(maxLookback, length)):
                histItem = evalItems[eventIndex, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                weight = decayGamma ** lookback
                
                for c in range(10):
                    if not inHistory[eventIndex, c]:
                        cand = evalCands[eventIndex, c]
                        c1 = trans1.get((histItem, cand), 0)
                        c2 = trans2.get((histItem, cand), 0)
                        if c1 > 0 or c2 > 0:
                            score = weight * ((float(c1) + 0.6 * float(c2)) / denominator)
                            transitionScores[eventIndex, c] += score
                            
    flatTrans = transitionScores.ravel()
    activeCount = int(np.sum(flatTrans > 0))
    print(f"  -> Boosted {activeCount:,} selective non-repeat transition candidates ({activeCount / len(flatTrans) * 100:.2f}%)")
    
    print("\nStep 5: Fusing Foundation, Attention Similarity, and Calibrated Transition Boost...")
    baseWithAttention = np.clip(foundationProbabilities + attentionScore, 1e-6, 1.0 - 1e-6)
    baseLogits = np.log(baseWithAttention / (1.0 - baseWithAttention))
    
    # Mild calibrated beta = 1.5 (avoids probability distortion while preserving ranking boost)
    beta = 1.5
    boostedLogits = baseLogits + beta * flatTrans
    finalProbabilities = 1.0 / (1.0 + np.exp(-boostedLogits))
    finalProbabilities = np.clip(finalProbabilities, 0.0, 1.0)
    
    print(f"\nFinal Probability Distribution:")
    print(f"  -> Mean: {finalProbabilities.mean():.6f}")
    print(f"  -> Std:  {finalProbabilities.std():.6f}")
    print(f"  -> Min:  {finalProbabilities.min():.6f}")
    print(f"  -> Max:  {finalProbabilities.max():.6f}")
    print(f"  -> Correlation with Champion V9: {np.corrcoef(championV9, finalProbabilities)[0, 1]:.5f}")
    
    # Read rowids
    with open(evalRowIdsPath, "r") as f:
        cleanRowIds = np.array([line.strip() for line in f if line.strip()])
        
    outputPath = os.path.join(os.path.dirname(__file__), "submission.csv")
    print(f"\nWriting submission file to {outputPath}...")
    
    with open(outputPath, "w", encoding="utf-8") as f:
        f.write("rowid,predicted_probability\n")
        for rowId, prob in zip(cleanRowIds, finalProbabilities):
            f.write(f"{rowId},{prob:.8f}\n")
            
    fileSizeMb = os.path.getsize(outputPath) / (1024.0 * 1024.0)
    print(f"  -> Wrote {len(cleanRowIds):,} rows ({fileSizeMb:.2f} MB)")
    
    # Copy to MFNonlinearHeadEnsemble folder as submission.csv
    mfSubmissionPath = os.path.join(mfDir, "submission.csv")
    with open(mfSubmissionPath, "w", encoding="utf-8") as f:
        f.write("rowid,predicted_probability\n")
        for rowId, prob in zip(cleanRowIds, finalProbabilities):
            f.write(f"{rowId},{prob:.8f}\n")
    print(f"  -> Synchronized submission to {mfSubmissionPath}")
    
    # Copy to workspace root submission.csv
    rootSubmissionPath = os.path.join(projectRoot, "submission.csv")
    with open(rootSubmissionPath, "w", encoding="utf-8") as f:
        f.write("rowid,predicted_probability\n")
        for rowId, prob in zip(cleanRowIds, finalProbabilities):
            f.write(f"{rowId},{prob:.8f}\n")
    print(f"  -> Synchronized submission to {rootSubmissionPath}")
    
    runComplianceAudit(outputPath, cleanRowIds)
    print(f"Submission generation finished successfully in {time.time() - startTime:.2f} seconds.")

if __name__ == "__main__":
    executeFinalSubmissionGeneration()
