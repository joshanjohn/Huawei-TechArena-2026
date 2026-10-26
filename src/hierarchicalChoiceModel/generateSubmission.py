import os
import time
import numpy as np
import pandas as pd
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
    print(" TechArena 2026 Phase 1: Balanced Tri-Base Choice Super-Ensemble V6")
    print(" Target: Public Leaderboard Score > 0.84")
    print("======================================================================\n")
    startTime = time.time()
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    L = lambda f: np.load(f).ravel()
    
    print("Step 1: Loading Balanced Multi-Base Foundations...")
    # Base 1 components (Out-of-fold AUC 0.8428)
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = L(os.path.join(mfDir, "headx_W7.npy"))
    e2eW7 = L(os.path.join(mfDir, "e2e_W7.npy"))
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    print(f"  -> Base 1 Representation (V8): mean={v8.mean():.6f}, std={v8.std():.6f}")
    
    # Base 3 components
    headbBothW7 = L(os.path.join(mfDir, "headb_both_W7.npy"))
    stackBothW7 = L(os.path.join(mfDir, "stackboth_W7.npy"))
    headxBothW7 = L(os.path.join(mfDir, "headxboth_W7.npy"))
    e2eBothW7 = L(os.path.join(mfDir, "e2eboth_W7.npy"))
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    print(f"  -> Base 3 Degree-Normalized SVD (Both): mean={bothBase.mean():.6f}, std={bothBase.std():.6f}")
    
    # Base 2 Cosine component
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    print(f"  -> Base 2 Cosine Direct Choice Head: mean={h2Test.mean():.6f}, std={h2Test.std():.6f}")
    
    # Balanced Tri-Base Foundation: 50% Base 1 + 40% Base 3 + 10% Base 2
    balancedBase = 0.50 * v8 + 0.40 * bothBase + 0.10 * h2Test
    championV9 = 0.35 * v8 + 0.65 * bothBase
    print(f"  -> Balanced Base Ensemble: mean={balancedBase.mean():.6f}, std={balancedBase.std():.6f}")
    print(f"  -> Correlation with Champion V9: {np.corrcoef(championV9, balancedBase)[0, 1]:.5f}")
    
    print("\nStep 2: Extracting Multi-Hop Sequential Transitions (1-step + 2-step skip)...")
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for dataset in [trainDict, evalDict]:
        hLens = dataset["e_hlen"]
        hItems = dataset["e_hitem"]
        for e in range(len(hLens)):
            length = hLens[e]
            if length >= 2:
                seq = hItems[e, :length]
                for a, b in zip(seq[:-1], seq[1:]):
                    trans1[(a, b)] += 1
                    itemOutDegrees[a] += 1
                if length >= 3:
                    for a, c in zip(seq[:-2], seq[2:]):
                        trans2[(a, c)] += 1
                        
    print(f"  -> Extracted {len(trans1):,} 1-step and {len(trans2):,} 2-step transitions.")
    
    print("\nStep 3: Computing Selective Markov Sequence Boost on Non-Repeat Candidates...")
    evalLens = evalDict["e_hlen"]
    evalItems = evalDict["e_hitem"]
    evalCands = evalDict["r_item"].reshape(-1, 10)
    
    m = evalItems >= 0
    inh = ((evalCands[:, :, None] == np.where(m, evalItems, -1)[:, None, :]).sum(2) > 0)
    
    numEvents = len(evalLens)
    transitionScores = np.zeros((numEvents, 10), dtype=np.float32)
    alpha = 5.0
    decayGamma = 0.70
    maxLookback = 5
    
    for e in range(numEvents):
        length = evalLens[e]
        if length > 0:
            for lookback in range(min(maxLookback, length)):
                histItem = evalItems[e, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                rw = decayGamma ** lookback
                
                for c in range(10):
                    if not inh[e, c]:
                        cand = evalCands[e, c]
                        c1 = trans1.get((histItem, cand), 0)
                        c2 = trans2.get((histItem, cand), 0)
                        if c1 > 0 or c2 > 0:
                            score = rw * ((float(c1) + 0.6 * float(c2)) / denominator)
                            transitionScores[e, c] += score
                            
    flatTrans = transitionScores.ravel()
    activeCount = int(np.sum(flatTrans > 0))
    print(f"  -> Boosted {activeCount:,} selective non-repeat transition candidates ({activeCount / len(flatTrans) * 100:.2f}%)")
    
    print("\nStep 4: Applying Bayesian Log-Odds Fusion (Beta = 2.5)...")
    baseLogits = np.log(np.clip(balancedBase, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(balancedBase, 1e-6, 1.0 - 1e-6)))
    beta = 2.5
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
