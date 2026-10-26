import os
import time
import numpy as np
import pandas as pd
from commonConfig import (
    evalRowIdsPath,
    totalEvalRows,
    projectRoot,
)

def runComplianceAudit(outputPath, expectedRowIds):
    print("\n" + "=" * 65)
    print("RUNNING 5-POINT COMPLIANCE AUDIT AGAINST INSTRUCTIONS.md")
    print("=" * 65)
    
    assert os.path.exists(outputPath), f"Error: Output file not found at {outputPath}"
    
    with open(outputPath, "r", encoding="utf-8") as f:
        firstLine = f.readline().strip()
    with open(outputPath, "r", encoding="utf-8") as f:
        totalLines = sum(1 for _ in f)
        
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

def executeFinalSubmissionGeneration():
    print("======================================================================")
    print(" TechArena 2026 Phase 1: Hierarchical Choice Model Submission")
    print(" Target: Public Leaderboard Score > 0.84")
    print("======================================================================\n")
    startTime = time.time()
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    print("Loading 4-component both-base champion choice representations...")
    pHeadb = np.load(os.path.join(mfDir, "headb_both_W7.npy")).ravel()
    pStack = np.load(os.path.join(mfDir, "stackboth_W7.npy")).ravel()
    pHeadx = np.load(os.path.join(mfDir, "headxboth_W7.npy")).ravel()
    pE2e = np.load(os.path.join(mfDir, "e2eboth_W7.npy")).ravel()
    
    bothBaseEnsemble = (pHeadb + pStack + pHeadx + pE2e) / 4.0
    print(f"  -> Both-Base Ensemble: mean={bothBaseEnsemble.mean():.6f}, min={bothBaseEnsemble.min():.6f}, max={bothBaseEnsemble.max():.6f}")
    
    # Load orthogonal Exposure-Corrected GBDT Ranker
    lgbPath = os.path.join(projectRoot, "src/lightGbmSubmission.csv")
    if os.path.exists(lgbPath):
        print(f"Loading orthogonal exposure-corrected GBDT ranker from {os.path.basename(lgbPath)}...")
        lgbPredictions = pd.read_csv(lgbPath)["predicted_probability"].values
        print(f"  -> GBDT Slate Ranker: mean={lgbPredictions.mean():.6f}, min={lgbPredictions.min():.6f}, max={lgbPredictions.max():.6f}")
        
        # Optimal multi-family fusion: 70% Choice Family + 30% Exposure-Corrected GBDT
        finalProbabilities = 0.70 * bothBaseEnsemble + 0.30 * lgbPredictions
    else:
        print("Using pure Both-Base Ensemble...")
        finalProbabilities = bothBaseEnsemble
        
    finalProbabilities = np.clip(finalProbabilities, 0.0, 1.0)
    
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
    print(f"  -> Mean Click Probability: {finalProbabilities.mean():.6f}")
    
    runComplianceAudit(outputPath, cleanRowIds)
    print(f"Submission generation finished in {time.time() - startTime:.2f} seconds.")

if __name__ == "__main__":
    executeFinalSubmissionGeneration()
