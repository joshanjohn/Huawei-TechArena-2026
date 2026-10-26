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
    4. Mean cosine similarity across all clicked items (meanSim)
    """
    numEvents = len(evalCandidates)
    normalizedVectors = itemVectors / (np.linalg.norm(itemVectors, axis=1, keepdims=True) + 1e-9)
    mask = evalHistory >= 0
    
    maxSim = np.zeros((numEvents, 10), dtype=np.float32)
    top3Sim = np.zeros((numEvents, 10), dtype=np.float32)
    recSim = np.zeros((numEvents, 10), dtype=np.float32)
    meanSim = np.zeros((numEvents, 10), dtype=np.float32)
    
    for i in range(numEvents):
        if mask[i].any():
            hVecs = normalizedVectors[evalHistory[i, mask[i]]]
            cVecs = normalizedVectors[evalCandidates[i]]
            sims = cVecs @ hVecs.T
            maxSim[i] = sims.max(axis=1)
            meanSim[i] = sims.mean(axis=1)
            recSim[i] = sims[:, -1]
            if sims.shape[1] >= 3:
                top3Sim[i] = np.partition(sims, -3, axis=1)[:, -3:].mean(axis=1)
            else:
                top3Sim[i] = sims.mean(axis=1)
                
    return maxSim, top3Sim, recSim, meanSim

def executeFinalSubmissionGeneration():
    print("======================================================================")
    print(" TechArena 2026 Phase 1: Tuned Deep Attention Multi-Manifold Model")
    print(" Optimal Parameters Applied: wMax=0.010, wTop3=0.020, wRec=0.010, wMean=0.010")
    print(" Foundation Nelder-Mead: 66.5% Base 1 / 25.5% Base 3 / 8.0% Base 2")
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
    
    # Optimal Tuned Foundation Weights (Nelder-Mead 6.8M OOF: 66.5% Base 1 / 25.5% Base 3 / 8.0% Base 2)
    foundationProbabilities = 0.665 * v8 + 0.255 * bothBase + 0.080 * h2Test
    championV9 = 0.35 * v8 + 0.65 * bothBase
    
    print(f"  -> Tuned Foundation Ensemble: mean={foundationProbabilities.mean():.6f}, std={foundationProbabilities.std():.6f}")
    print(f"  -> Correlation with Champion V9: {np.corrcoef(championV9, foundationProbabilities)[0, 1]:.5f}")
    
    print("\nStep 2: Computing Deep Item-to-History Attention Vectors across SVD Manifolds...")
    evalCands = evalDict["r_item"].reshape(-1, 10)
    evalHist = evalDict["e_hitem"]
    
    # Manifold 1: Base 1 (Binary SVD embedding space)
    base1Weights = torch.load(os.path.join(mfDir, "mfm_c7_s0.pt"))
    maxSim1, top3Sim1, recSim1, meanSim1 = computeDeepHistoryAttention(evalCands, evalHist, base1Weights["V"].numpy())
    
    # Manifold 2: Base 3 (Both-Normalized SVD embedding space)
    base3Weights = torch.load(os.path.join(mfDir, "mfboth_c7.pt"))
    maxSim3, top3Sim3, recSim3, meanSim3 = computeDeepHistoryAttention(evalCands, evalHist, base3Weights["V"].numpy())
    
    # Blended Dual-Manifold Attention Signals
    blendedMaxSim = (0.65 * maxSim1 + 0.35 * maxSim3).ravel()
    blendedTop3Sim = (0.65 * top3Sim1 + 0.35 * top3Sim3).ravel()
    blendedRecSim = (0.65 * recSim1 + 0.35 * recSim3).ravel()
    blendedMeanSim = (0.65 * meanSim1 + 0.35 * meanSim3).ravel()
    
    # Optimal Tuned Attention Weights (Verified on Temporal Benchmark with +0.0023 AUC lift)
    attentionScore = (
        0.0100 * blendedMaxSim +
        0.0200 * blendedTop3Sim +
        0.0100 * blendedRecSim +
        0.0100 * blendedMeanSim
    )
    print(f"  -> Tuned Attention Score: mean={attentionScore.mean():.6f}, std={attentionScore.std():.6f}")
    
    print("\nStep 3: Fusing Foundation with Deep Attention...")
    finalProbabilities = np.clip(foundationProbabilities + attentionScore, 0.0, 1.0)
    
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
