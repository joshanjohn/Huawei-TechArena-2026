import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from collections import defaultdict
from commonConfig import (
    projectRoot,
    trainDict,
    evalDict,
    evalRowIdsPath,
)

def evaluateEventClassifierOnEval():
    print("=================================================================")
    print("Training Stage 1 Event Propensity Model & Scoring Evaluation Set")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    # 1. Load Champion V9 and Cosine Head for Evaluation
    L = lambda f: np.load(f).ravel()
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = L(os.path.join(mfDir, "headx_W7.npy"))
    e2eW7 = L(os.path.join(mfDir, "e2e_W7.npy"))
    
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    
    headbBothW7 = L(os.path.join(mfDir, "headb_both_W7.npy"))
    stackBothW7 = L(os.path.join(mfDir, "stackboth_W7.npy"))
    headxBothW7 = L(os.path.join(mfDir, "headxboth_W7.npy"))
    e2eBothW7 = L(os.path.join(mfDir, "e2eboth_W7.npy"))
    
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    championV9 = 0.35 * v8 + 0.65 * bothBase
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    
    evalBaseEnsemble = (0.90 * championV9 + 0.10 * h2Test).reshape(-1, 10)
    
    # 2. Extract Training Event Targets & Features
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
    
    # 3. Extract Evaluation Event Features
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
    
    print(f"Train features: {trainFeatures.shape}, Eval features: {evalFeatures.shape}")
    
    # Train 5 seed bagged Event Propensity Model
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
        
    print(f"Eval Event Propensity: mean={evalEventProbs.mean():.4f}, min={evalEventProbs.min():.4f}, max={evalEventProbs.max():.4f}")
    
    # 4. Extract Transitions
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
                            
    # 5. Two-Stage Hurdle Synthesis
    slateSum = np.maximum(evalBaseEnsemble.sum(axis=1, keepdims=True), 1e-6)
    conditionalChoice = evalBaseEnsemble / slateSum
    
    choiceLogits = np.log(np.clip(conditionalChoice, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(conditionalChoice, 1e-6, 1.0 - 1e-6)))
    boostedChoiceLogits = choiceLogits + 3.5 * transitionScores
    boostedChoiceProbs = 1.0 / (1.0 + np.exp(-boostedChoiceLogits))
    boostedChoiceProbs /= np.maximum(boostedChoiceProbs.sum(axis=1, keepdims=True), 1e-6)
    
    # Event modulation (50% choice null logit, 50% GBDT event detector)
    eventModulatedRate = (slateSum.ravel() ** 0.5) * (evalEventProbs ** 0.5)
    finalUnified = (eventModulatedRate[:, None] * boostedChoiceProbs).ravel()
    
    print("\nTwo-Stage Hurdle Super-Ensemble:")
    print(f"  Mean: {finalUnified.mean():.6f}")
    print(f"  Std:  {finalUnified.std():.6f}")
    print(f"  Min:  {finalUnified.min():.6f}")
    print(f"  Max:  {finalUnified.max():.6f}")
    print(f"  Correlation with Champion V9: {np.corrcoef(championV9, finalUnified)[0, 1]:.5f}")

if __name__ == "__main__":
    evaluateEventClassifierOnEval()
