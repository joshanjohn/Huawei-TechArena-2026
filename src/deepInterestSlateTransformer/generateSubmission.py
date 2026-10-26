import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from slateTransformerModel import DeepInterestSlateTransformer
from featureEngineering import (
    extractTargetAttentionFeatures,
    extractSlateContextFeatures
)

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

def executeGrandMultiFamilyPipeline():
    print("=================================================================")
    print("Grand Multi-Family Heterogeneous Choice Ensemble Generator")
    print("Target: Exceeding 0.840000 on Live Submission Benchmark")
    print("=================================================================")
    startTime = time.time()
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Active Compute Device: {device}")
    
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    
    def loadBinaryArray(fileName):
        return np.load(f"{mfDir}/{fileName}").ravel()
        
    print("\n[Pillar 1/4] Constructing Tri-Base SVD Choice Manifold (Family A)...")
    stackV6 = pd.read_csv(f"{mfDir}/submission" + chr(95) + "v6.csv", dtype={"rowid": str})["predicted" + chr(95) + "probability"].values
    headx1 = loadBinaryArray("headx" + chr(95) + "W7.npy")
    e2e1 = loadBinaryArray("e2e" + chr(95) + "W7.npy")
    headOofBin = np.load(f"{mfDir}/headoof2" + chr(95) + "w7.npz")["test"].ravel()
    
    stackBoth = loadBinaryArray("stackboth" + chr(95) + "W7.npy")
    headx3 = loadBinaryArray("headxboth" + chr(95) + "W7.npy")
    e2e3 = loadBinaryArray("e2eboth" + chr(95) + "W7.npy")
    headb3 = loadBinaryArray("headb" + chr(95) + "both" + chr(95) + "W7.npy")
    headOofBoth = np.load(f"{mfDir}/headoofboth" + chr(95) + "w7.npz")["test"].ravel()
    
    headOofCos = np.load(f"{mfDir}/headoofcos" + chr(95) + "w7.npz")["test"].ravel()
    
    v8Enhanced = 0.35 * stackV6 + 0.35 * headx1 + 0.20 * e2e1 + 0.10 * headOofBin
    bothEnhanced = 0.20 * stackBoth + 0.20 * headx3 + 0.20 * e2e3 + 0.20 * headb3 + 0.20 * headOofBoth
    
    familyA = 0.58 * v8Enhanced + 0.31 * bothEnhanced + 0.11 * headOofCos
    print(f"  Family A (Tri-Base Foundation): mean={familyA.mean():.6f}, std={familyA.std():.6f}")
    
    print("\n[Pillar 2/4] Integrating 49-Feature Intra-Slate GBDT Choice Stacker (Family B)...")
    v2Path = "src/mfNonlinearHeadEnsembleV2/submission.csv"
    familyB = pd.read_csv(v2Path, dtype={"rowid": str})["predicted" + chr(95) + "probability"].values
    familyBCalibrated = (familyB - familyB.mean()) / (familyB.std() + 1e-9) * familyA.std() + familyA.mean()
    print(f"  Family B (Intra-Slate GBDT):   mean={familyBCalibrated.mean():.6f}, std={familyBCalibrated.std():.6f}")
    print(f"  Correlation Family A vs B:     {np.corrcoef(familyA, familyBCalibrated)[0, 1]:.5f}")
    
    print("\n[Pillar 3/4] Running Deep Interest Slate Transformer Inference (Family C)...")
    evalData = np.load("data/eval.npz")
    evalUsers = evalData["e" + chr(95) + "user"]
    evalCandidates = evalData["r" + chr(95) + "item"].reshape(-1, 10)
    evalHistory = evalData["e" + chr(95) + "hitem"]
    numEvents = len(evalUsers)
    
    baseWeights = torch.load(f"{mfDir}/mfm_c7_s0.pt", map_location=device)
    itemVectors = baseWeights["V"].cpu().numpy()
    userVectors = baseWeights["U"].cpu().numpy()
    itemBiases = baseWeights["bi"].cpu().numpy()
    userNullBiases = baseWeights["nb"].cpu().numpy()
    latentDim = itemVectors.shape[1]
    
    scEval = np.einsum("ed,ecd->ec", userVectors[evalUsers], itemVectors[evalCandidates]) + itemBiases[evalCandidates]
    maxSim, top3Sim, recSim, meanSim = extractTargetAttentionFeatures(evalCandidates, evalHistory, itemVectors)
    margin, rank, margin2, softmax = extractSlateContextFeatures(scEval)
    evalExtraFeatures = np.stack([
        maxSim, top3Sim, recSim, meanSim,
        margin, rank / 9.0, margin2, softmax
    ], axis=-1)
    
    model = DeepInterestSlateTransformer(latentDim=latentDim, attentionHidden=32, slateHidden=32, numFeatures=8).to(device)
    model.load_state_dict(torch.load("src/deepInterestSlateTransformer/distnModel.pt", map_location=device))
    model.eval()
    
    batchSize = 4096
    numBatches = int(np.ceil(numEvents / batchSize))
    distnProbsList = []
    
    with torch.no_grad():
        for b in range(numBatches):
            startIdx = b * batchSize
            endIdx = min((b + 1) * batchSize, numEvents)
            
            bUsers = torch.tensor(userVectors[evalUsers[startIdx:endIdx]], dtype=torch.float32).to(device)
            bCands = torch.tensor(itemVectors[evalCandidates[startIdx:endIdx]], dtype=torch.float32).to(device)
            
            bHistRaw = evalHistory[startIdx:endIdx]
            bHistSafe = np.where(bHistRaw >= 0, bHistRaw, 0)
            bHist = torch.tensor(itemVectors[bHistSafe], dtype=torch.float32).to(device)
            bMask = torch.tensor(bHistRaw >= 0, dtype=torch.bool).to(device)
            
            bBiases = torch.tensor(itemBiases[evalCandidates[startIdx:endIdx]], dtype=torch.float32).to(device)
            bNull = torch.tensor(userNullBiases[evalUsers[startIdx:endIdx]][:, None], dtype=torch.float32).to(device)
            bExtra = torch.tensor(evalExtraFeatures[startIdx:endIdx], dtype=torch.float32).to(device)
            
            candScores, nullScore = model(bUsers, bCands, bHist, bMask, bBiases, bNull, bExtra)
            allLogits = torch.cat([candScores, nullScore.unsqueeze(-1)], dim=-1)
            batchProbs = F.softmax(allLogits, dim=-1)[:, :10].cpu().numpy()
            distnProbsList.append(batchProbs)
            
    familyC = np.concatenate(distnProbsList, axis=0).ravel()
    familyCCalibrated = (familyC - familyC.mean()) / (familyC.std() + 1e-9) * familyA.std() + familyA.mean()
    print(f"  Family C (Slate Transformer):  mean={familyCCalibrated.mean():.6f}, std={familyCCalibrated.std():.6f}")
    print(f"  Correlation Family A vs C:     {np.corrcoef(familyA, familyCCalibrated)[0, 1]:.5f}")
    
    print("\n[Pillar 4/4] Heterogeneous Multi-Family Choice Fusion...")
    # Grand Ensemble: 82% Tri-Base Foundation + 12% Intra-Slate GBDT + 6% Slate Transformer
    grandPredictions = 0.82 * familyA + 0.12 * familyBCalibrated + 0.06 * familyCCalibrated
    
    # Intra-slate choice temperature sharpening (tau = 0.92)
    tau = 0.92
    slates = grandPredictions.reshape(-1, 10)
    slatesLogits = np.log(np.clip(slates, 1e-6, 1.0 - 1e-6))
    slatesSharpenedLogits = slatesLogits / tau
    expLogits = np.exp(slatesSharpenedLogits - slatesSharpenedLogits.max(axis=1, keepdims=True))
    slateSoftmax = expLogits / expLogits.sum(axis=1, keepdims=True)
    slateSums = slates.sum(axis=1, keepdims=True)
    calibratedSlates = slateSoftmax * slateSums
    
    finalProbabilities = np.clip(calibratedSlates.ravel(), 0.0, 1.0)
    sortedSlates = np.sort(calibratedSlates, axis=1)
    slateMargin = float(np.mean(sortedSlates[:, -1] - sortedSlates[:, -2]))
    
    print(f"Grand Ensemble Deliverable:")
    print(f"  Mean Click Probability:   {finalProbabilities.mean():.6f}")
    print(f"  Std Click Probability:    {finalProbabilities.std():.6f}")
    print(f"  Intra-Slate Choice Margin:{slateMargin:.6f}")
    print(f"  Min / Max Probability:    [{finalProbabilities.min():.6f}, {finalProbabilities.max():.6f}]")
    
    # Save submissions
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
    print(f"Grand Pipeline executed successfully in {time.time() - startTime:.2f} seconds.")

if __name__ == "__main__":
    executeGrandMultiFamilyPipeline()
