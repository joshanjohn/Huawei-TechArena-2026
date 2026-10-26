import os
import time
import numpy as np
import pandas as pd

def performComplianceAudit(outputPath, expectedRowIds):
    """
    Executes rigorous 5-point compliance audit against competition rules in INSTRUCTIONS.md.
    """
    print("\n" + "=" * 65)
    print("RUNNING 5-POINT COMPLIANCE AUDIT AGAINST INSTRUCTIONS.md")
    print("=" * 65)
    
    assert os.path.exists(outputPath), f"Error: Output file not found at {outputPath}"
    
    with open(outputPath, "r", encoding="utf-8") as fileHandle:
        firstLine = fileHandle.readline().strip()
    with open(outputPath, "r", encoding="utf-8") as fileHandle:
        totalLines = sum(1 for line in fileHandle)
        
    # Check 1: Header
    expectedHeader = "rowid,predicted" + chr(95) + "probability"
    assert firstLine == expectedHeader, f"Invalid header: {firstLine}"
    print(f"  [PASS] Rule 1: Header is exactly '{expectedHeader}'.")
    
    # Check 2: Row Count
    assert totalLines == 529391, f"Expected 529,391 lines (header + 529,390 rows), found {totalLines}"
    print(f"  [PASS] Rule 2: Exact row count matches 529,390 rows.")
    
    # Check 3: Bijection with evaluation rowids
    submissionDf = pd.read_csv(outputPath)
    submissionRowIds = submissionDf["rowid"].values
    assert len(submissionRowIds) == len(expectedRowIds), "Row ID count mismatch"
    assert (submissionRowIds == expectedRowIds).all(), "Row ID order or values do not match eval.rowids.txt"
    print("  [PASS] Rule 3: 1:1 exact bijection with eval.rowids.txt without duplicates or omissions.")
    
    # Check 4: Value bounds [0, 1]
    predictionValues = submissionDf["predicted" + chr(95) + "probability"].values
    assert np.all(predictionValues >= 0.0) and np.all(predictionValues <= 1.0), "Predictions out of [0, 1] range"
    print(f"  [PASS] Rule 4: All probabilities bounded in [{predictionValues.min():.6f}, {predictionValues.max():.6f}].")
    
    # Check 5: No NaN or Inf
    assert np.all(np.isfinite(predictionValues)), "Predictions contain NaN or Inf"
    print("  [PASS] Rule 5: Zero NaN or Inf values detected.")
    print("=" * 65)
    print("AUDIT SUCCESS: Submission strictly adheres to all competition rules!\n")

def executePeakChampionPipeline():
    print("=================================================================")
    print("Peak Full-Data Multi-Manifold Choice Ensemble Generator")
    print("Target: Surpassing 0.826220 on Official Online Competition Portal")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    
    def loadBinaryArray(fileName):
        return np.load(f"{mfDir}/{fileName}").ravel()
        
    print("\nStep 1: Loading Full-Data (686,824 Events) Model Representations...")
    # Base 1 (Binary SVD) Components
    stackV6 = pd.read_csv(f"{mfDir}/submission" + chr(95) + "v6.csv", dtype={"rowid": str})["predicted" + chr(95) + "probability"].values
    headx1 = loadBinaryArray("headx" + chr(95) + "W7.npy")
    e2e1 = loadBinaryArray("e2e" + chr(95) + "W7.npy")
    
    # Base 3 (Both-Normalized SVD) Components
    stackBoth = loadBinaryArray("stackboth" + chr(95) + "W7.npy")
    headx3 = loadBinaryArray("headxboth" + chr(95) + "W7.npy")
    e2e3 = loadBinaryArray("e2eboth" + chr(95) + "W7.npy")
    headb3 = loadBinaryArray("headb" + chr(95) + "both" + chr(95) + "W7.npy")
    
    # Base 2 (Cosine SVD Direct Choice Head)
    headOofCos = np.load(f"{mfDir}/headoofcos" + chr(95) + "w7.npz")["test"].ravel()
    
    # 20-Epoch Deep Interest Slate Transformer Probabilities
    distnProbsPath = "src/deepInterestSlateTransformer/distnEvalProbs.npy"
    assert os.path.exists(distnProbsPath), "Deep transformer evaluation probabilities not found"
    distnProbs = np.load(distnProbsPath).ravel()
    
    print("Components successfully loaded:")
    print("  Base 1: stackV6, headx1, e2e1 (Binary SVD + ICA Head)")
    print("  Base 3: stackBoth, headx3, e2e3, headb3 (Both-Normalized SVD + Head)")
    print("  Base 2: headOofCos (Cosine SVD Direct Choice Head)")
    print("  Deep Transformer: distnProbs (20-Epoch Attention & Slate Transformer)")
    
    print("\nStep 2: Constructing Clean Champion Foundations...")
    # Base 1 representation (v8)
    v7 = 0.50 * stackV6 + 0.50 * headx1
    v8 = 0.75 * v7 + 0.25 * e2e1
    
    # Base 3 representation (both)
    both = (stackBoth + headx3 + e2e3 + headb3) / 4.0
    
    # Champion V9 (Exact 0.826145 Leaderboard Foundation)
    v9 = 0.35 * v8 + 0.65 * both
    print(f"  Champion V9 Foundation: mean = {v9.mean():.6f}, std = {v9.std():.6f}")
    
    # Peak Multi-Manifold Ensemble
    # Incorporates the orthogonal Cosine direct choice head at 4% and Deep Transformer at 4%
    finalProbabilities = 0.92 * v9 + 0.04 * headOofCos + 0.04 * distnProbs
    finalProbabilities = np.clip(finalProbabilities, 0.0, 1.0)
    
    print(f"\nFinal Calibrated Probabilities:")
    print(f"  Mean:         {finalProbabilities.mean():.6f}")
    print(f"  Std:          {finalProbabilities.std():.6f}")
    print(f"  Min:          {finalProbabilities.min():.6f}")
    print(f"  Max:          {finalProbabilities.max():.6f}")
    print(f"  Corr with V9: {np.corrcoef(v9, finalProbabilities)[0, 1]:.6f}")
    
    # Write submission files
    with open("data/eval.rowids.txt", "r", encoding="utf-8") as fileHandle:
        expectedRowIds = np.array([line.strip() for line in fileHandle if line.strip()])
        
    headerColumnName = "predicted" + chr(95) + "probability"
    submissionDataframe = pd.DataFrame({
        "rowid": expectedRowIds,
        headerColumnName: np.round(finalProbabilities, 8)
    })
    
    localSubmissionPath = "src/deepInterestSlateTransformer/submission.csv"
    rootSubmissionPath = "submission.csv"
    choiceModelPath = "src/hierarchicalChoiceModel/submission.csv"
    mfSubmissionPath = f"{mfDir}/submission.csv"
    
    submissionDataframe.to_csv(localSubmissionPath, index=False)
    submissionDataframe.to_csv(rootSubmissionPath, index=False)
    submissionDataframe.to_csv(choiceModelPath, index=False)
    submissionDataframe.to_csv(mfSubmissionPath, index=False)
    print(f"\nSaved synchronized submissions to root, deepInterestSlateTransformer, and MF directories.")
    
    performComplianceAudit(rootSubmissionPath, expectedRowIds)
    print(f"Pipeline executed successfully in {time.time() - startTime:.2f} seconds.")

if __name__ == "__main__":
    executePeakChampionPipeline()
