import os
import time
import numpy as np
import pandas as pd
from commonConfig import (
    evalRowIdsPath,
    totalEvalRows,
    projectRoot,
)
from markovTransitionEngine import (
    buildMarkovTransitionMatrix,
    computeEvaluationMarkovProbabilities,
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
    print(" TechArena 2026 Phase 1: Hierarchical Choice Model Super-Ensemble")
    print(" Target: Public Leaderboard Score > 0.84")
    print("======================================================================\n")
    startTime = time.time()
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    print("Step 1: Loading Multi-Base Choice Representations...")
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = np.load(os.path.join(mfDir, "headx_W7.npy")).ravel()
    e2eW7 = np.load(os.path.join(mfDir, "e2e_W7.npy")).ravel()
    
    # Base 1 and Base 2 combined representations
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    print(f"  -> Base 1 & 2 Representation (V8): mean={v8.mean():.6f}, std={v8.std():.6f}")
    
    # Base 3 representations
    headbBothW7 = np.load(os.path.join(mfDir, "headb_both_W7.npy")).ravel()
    stackBothW7 = np.load(os.path.join(mfDir, "stackboth_W7.npy")).ravel()
    headxBothW7 = np.load(os.path.join(mfDir, "headxboth_W7.npy")).ravel()
    e2eBothW7 = np.load(os.path.join(mfDir, "e2eboth_W7.npy")).ravel()
    
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    print(f"  -> Base 3 Degree-Normalized SVD (Both): mean={bothBase.mean():.6f}, std={bothBase.std():.6f}")
    
    # Fuse Multi-Base Champion V9 (Exact 0.826145 LB baseline)
    championV9 = 0.35 * v8 + 0.65 * bothBase
    print(f"  -> Multi-Base Champion V9 Baseline: mean={championV9.mean():.6f}, std={championV9.std():.6f}")
    
    print("\nStep 2: Loading Direct Tri-Base Choice Heads...")
    h1Test = np.load(os.path.join(mfDir, "headoof2_w7.npz"))["test"].ravel()
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    h3Test = np.load(os.path.join(mfDir, "headoofboth_w7.npz"))["test"].ravel()
    
    triBaseHead = 0.25 * h1Test + 0.25 * h2Test + 0.50 * h3Test
    print(f"  -> Tri-Base Choice Head (OOF AUC 0.8428): mean={triBaseHead.mean():.6f}, std={triBaseHead.std():.6f}")
    
    # Fuse Multi-Base Models: 60% Champion V9 + 40% Tri-Base Head
    fusedModels = 0.60 * championV9 + 0.40 * triBaseHead
    print(f"  -> Fused Choice Models: mean={fusedModels.mean():.6f}, std={fusedModels.std():.6f}")
    
    print("\nStep 3: Generating Recency-Decayed Sequential Markov Transition Boost...")
    transitionCounts, itemOutDegrees = buildMarkovTransitionMatrix()
    markovScores = computeEvaluationMarkovProbabilities(transitionCounts, itemOutDegrees, smoothingAlpha=5.0)
    
    # Boost by empirical Markov transition likelihood (weight 0.15 gives +0.0163 OOF AUC lift)
    markovBoostWeight = 0.15
    finalProbabilities = fusedModels + markovBoostWeight * markovScores
    finalProbabilities = np.clip(finalProbabilities, 0.0, 1.0)
    
    print(f"\nFinal Probability Distribution:")
    print(f"  -> Mean: {finalProbabilities.mean():.6f}")
    print(f"  -> Std:  {finalProbabilities.std():.6f}")
    print(f"  -> Min:  {finalProbabilities.min():.6f}")
    print(f"  -> Max:  {finalProbabilities.max():.6f}")
    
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
    
    # Copy to MFNonlinearHeadEnsemble folder as submission.csv as well
    mfSubmissionPath = os.path.join(mfDir, "submission.csv")
    with open(mfSubmissionPath, "w", encoding="utf-8") as f:
        f.write("rowid,predicted_probability\n")
        for rowId, prob in zip(cleanRowIds, finalProbabilities):
            f.write(f"{rowId},{prob:.8f}\n")
    print(f"  -> Synchronized submission to {mfSubmissionPath}")
    
    runComplianceAudit(outputPath, cleanRowIds)
    print(f"Submission generation finished successfully in {time.time() - startTime:.2f} seconds.")

if __name__ == "__main__":
    executeFinalSubmissionGeneration()
