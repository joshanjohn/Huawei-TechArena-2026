import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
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
    print(" TechArena 2026 Phase 1: Hierarchical Two-Stage Choice Super-Ensemble")
    print(" Target: Public Leaderboard Score > 0.84")
    print("======================================================================\n")
    startTime = time.time()
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    print("Step 1: Loading Full Multi-Base Champion V9 Foundation...")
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
    
    # Champion V9 Baseline (Proven 0.826145 LB baseline)
    championV9 = 0.35 * v8 + 0.65 * bothBase
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    
    # Fused Base: 90% Champion V9 + 10% Cosine Direct Choice Head
    evalBaseEnsemble = (0.90 * championV9 + 0.10 * h2Test).reshape(-1, 10)
    print(f"  -> Fused Base Ensemble: mean={evalBaseEnsemble.mean():.6f}, std={evalBaseEnsemble.std():.6f}")
    
    print("\nStep 2: Training Stage 1 Event Click Propensity Classifier (Across-Slate Detection)...")
    trainClicks = trainDict["r_click"].reshape(-1, 10)
    trainHasClick = (trainClicks.sum(axis=1) > 0).astype(int)
    
    idxs = [np.load(os.path.join(mfDir, f"oof_w7_f{k}.npz"))["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    trainHBoth = np.load(os.path.join(mfDir, "headoofboth_w7.npz"))["hp"].reshape(-1, 10)
    
    trainUsers = trainDict["e_user"][allIdx]
    trainHlens = trainDict["e_hlen"][allIdx].astype(float)
    trainTs = trainDict["e_ts"][allIdx]
    trainHts = trainDict["e_hts"][allIdx]
    trainCands = trainDict["r_item"].reshape(-1, 10)[allIdx]
    
    itemPopularity = np.bincount(trainDict["r_item"], minlength=50000)
    
    numUsers = 54457
    userTotalEvents = np.bincount(trainUsers, minlength=numUsers)
    userTotalClicks = np.bincount(trainUsers, weights=trainHasClick, minlength=numUsers)
    globalClickRate = float(trainHasClick.mean())
    priorWeight = 5.0
    
    trainUserRates = (userTotalClicks[trainUsers] + priorWeight * globalClickRate) / (userTotalEvents[trainUsers] + priorWeight)
    trainUserLogEvents = np.log1p(userTotalEvents[trainUsers])
    
    trainLastClickTs = np.where(trainHlens > 0, trainHts[np.arange(len(allIdx)), np.maximum(trainHlens.astype(int) - 1, 0)], 0)
    trainGapMinutes = np.log1p(np.maximum(trainTs - trainLastClickTs, 0) / 60.0)
    
    trainFeatures = np.column_stack([
        trainHBoth.sum(axis=1),
        trainHBoth.max(axis=1),
        trainUserRates,
        trainUserLogEvents,
        trainHlens,
        trainGapMinutes,
        np.log1p(itemPopularity[trainCands].max(axis=1)),
        np.log1p(itemPopularity[trainCands].mean(axis=1)),
    ]).astype(np.float32)
    
    evalUsers = evalDict["e_user"]
    evalHlens = evalDict["e_hlen"].astype(float)
    evalTs = evalDict["e_ts"]
    evalHts = evalDict["e_hts"]
    evalCands = evalDict["r_item"].reshape(-1, 10)
    
    evalUserRates = (userTotalClicks[evalUsers] + priorWeight * globalClickRate) / (userTotalEvents[evalUsers] + priorWeight)
    evalUserLogEvents = np.log1p(userTotalEvents[evalUsers])
    
    evalLastClickTs = np.where(evalHlens > 0, evalHts[np.arange(len(evalUsers)), np.maximum(evalHlens.astype(int) - 1, 0)], 0)
    evalGapMinutes = np.log1p(np.maximum(evalTs - evalLastClickTs, 0) / 60.0)
    
    evalFeatures = np.column_stack([
        evalBaseEnsemble.sum(axis=1),
        evalBaseEnsemble.max(axis=1),
        evalUserRates,
        evalUserLogEvents,
        evalHlens,
        evalGapMinutes,
        np.log1p(itemPopularity[evalCands].max(axis=1)),
        np.log1p(itemPopularity[evalCands].mean(axis=1)),
    ]).astype(np.float32)
    
    lgbParams = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "verbose": -1,
        "n_jobs": 4,
    }
    
    evalEventProbs = np.zeros(len(evalUsers), dtype=np.float32)
    for seed in range(5):
        params = dict(lgbParams, random_state=seed)
        ds = lgb.Dataset(trainFeatures, trainHasClick)
        booster = lgb.train(params, ds, num_boost_round=150)
        evalEventProbs += booster.predict(evalFeatures) / 5.0
        
    print(f"  -> Predicted Eval Event Click Propensities: mean={evalEventProbs.mean():.4f}, min={evalEventProbs.min():.4f}, max={evalEventProbs.max():.4f}")
    
    print("\nStep 3: Extracting Deep Multi-Hop Sequential Transitions (1-step + 2-step skip)...")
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
    
    print("\nStep 4: Computing Lookback Depth 7 Markov Boost on Non-Repeat Candidates...")
    m = evalDict["e_hitem"] >= 0
    inh = ((evalCands[:, :, None] == np.where(m, evalDict["e_hitem"], -1)[:, None, :]).sum(2) > 0)
    
    numEvents = len(evalUsers)
    transitionScores = np.zeros((numEvents, 10), dtype=np.float32)
    alpha = 5.0
    decayGamma = 0.75
    maxLookback = 7
    
    for e in range(numEvents):
        length = evalDict["e_hlen"][e]
        if length > 0:
            for lookback in range(min(maxLookback, length)):
                histItem = evalDict["e_hitem"][e, length - 1 - lookback]
                outDegree = itemOutDegrees[histItem]
                denominator = float(outDegree) + alpha
                rw = decayGamma ** lookback
                
                for c in range(10):
                    if not inh[e, c]:
                        cand = evalCands[e, c]
                        c1 = trans1.get((histItem, cand), 0)
                        c2 = trans2.get((histItem, cand), 0)
                        if c1 > 0 or c2 > 0:
                            transitionScores[e, c] += rw * ((float(c1) + 0.6 * float(c2)) / denominator)
                            
    print(f"  -> Boosted {np.sum(transitionScores > 0):,} selective non-repeat transition candidates.")
    
    print("\nStep 5: Synthesizing Two-Stage Hurdle Probability Model...")
    slateSum = np.maximum(evalBaseEnsemble.sum(axis=1, keepdims=True), 1e-6)
    conditionalChoice = evalBaseEnsemble / slateSum
    
    choiceLogits = np.log(np.clip(conditionalChoice, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(conditionalChoice, 1e-6, 1.0 - 1e-6)))
    boostedChoiceLogits = choiceLogits + 3.5 * transitionScores
    boostedChoiceProbs = 1.0 / (1.0 + np.exp(-boostedChoiceLogits))
    boostedChoiceProbs /= np.maximum(boostedChoiceProbs.sum(axis=1, keepdims=True), 1e-6)
    
    # Hierarchical Hurdle Modulation (50% Choice Null Logit, 50% GBDT Event Detector)
    eventModulatedRate = (slateSum.ravel() ** 0.5) * (evalEventProbs ** 0.5)
    finalProbabilities = (eventModulatedRate[:, None] * boostedChoiceProbs).ravel()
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
