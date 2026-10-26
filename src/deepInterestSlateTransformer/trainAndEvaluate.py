import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score as rocAucScore
from slateTransformerModel import DeepInterestSlateTransformer
from featureEngineering import (
    extractTargetAttentionFeatures,
    extractSlateContextFeatures
)

def runFullDataTrainingAndEvaluation():
    print("=================================================================")
    print("Training Deep Interest Slate Transformer (20 Full Epochs)")
    print("Hardware: Apple Silicon MPS / Dual-Objective AUC Optimization")
    print("=================================================================")
    overallStartTime = time.time()
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Active Compute Device: {device}")
    
    trainData = np.load("data/train.npz")
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    
    # Load foundational representations
    baseWeights = torch.load(f"{mfDir}/mfm_c7_s0.pt", map_location="cpu")
    itemVectors = baseWeights["V"].numpy()
    userVectors = baseWeights["U"].numpy()
    itemBiases = baseWeights["bi"].numpy()
    userNullBiases = baseWeights["nb"].numpy()
    
    latentDim = itemVectors.shape[1]
    
    # Temporal Split: Days 0-4 Fit (490,420 events), Day 5+ Test (tf: 43,964 events)
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (trainData["e" + chr(95) + "ts"] - baseTimestamp) // secondsInDay
    cutoffDay = 5
    
    fitIndices = np.flatnonzero(days < cutoffDay)
    testIndices = np.flatnonzero(days >= cutoffDay)
    testUsers = trainData["e" + chr(95) + "user"][testIndices]
    uniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    tf = testIndices[np.sort(firstIndices)]
    
    numFitEvents = len(fitIndices)
    numTfEvents = len(tf)
    print(f"Total Fit events (Days 0-4):       {numFitEvents:,} ({numFitEvents * 10:,} rows)")
    print(f"Total Validation events (tf Day 5): {numTfEvents:,} ({numTfEvents * 10:,} rows)")
    
    # Prepare validation arrays
    print("\nPreparing Validation Tensors...")
    tfUsers = trainData["e" + chr(95) + "user"][tf]
    tfCandidates = trainData["r" + chr(95) + "item"].reshape(-1, 10)[tf]
    tfHistory = trainData["e" + chr(95) + "hitem"][tf]
    tfLabels = trainData["r" + chr(95) + "click"].reshape(-1, 10)[tf]
    tfFlatLabels = tfLabels.ravel()
    
    # Baseline Choice AUC on tf
    scTf = np.einsum("ed,ecd->ec", userVectors[tfUsers], itemVectors[tfCandidates]) + itemBiases[tfCandidates]
    nullLogitsTf = userNullBiases[tfUsers][:, None]
    logitsTf = np.concatenate([scTf, nullLogitsTf], 1)
    logitsTf -= logitsTf.max(1, keepdims=True)
    baseProbsTf = (np.exp(logitsTf) / np.exp(logitsTf).sum(1, keepdims=True))[:, :10]
    baselineAuc = rocAucScore(tfFlatLabels, baseProbsTf.ravel())
    print(f"Baseline Choice AUC on Cutoff tf: {baselineAuc:.6f}")
    
    # Extract validation features
    maxSimTf, top3SimTf, recSimTf, meanSimTf = extractTargetAttentionFeatures(tfCandidates, tfHistory, itemVectors)
    marginTf, rankTf, margin2Tf, softmaxTf = extractSlateContextFeatures(scTf)
    
    valExtraFeatures = np.stack([
        maxSimTf, top3SimTf, recSimTf, meanSimTf,
        marginTf, rankTf / 9.0, margin2Tf, softmaxTf
    ], axis=-1)
    
    valExtraTensor = torch.tensor(valExtraFeatures, dtype=torch.float32).to(device)
    valUserTensor = torch.tensor(userVectors[tfUsers], dtype=torch.float32).to(device)
    valCandTensor = torch.tensor(itemVectors[tfCandidates], dtype=torch.float32).to(device)
    
    valHistSafe = np.where(tfHistory >= 0, tfHistory, 0)
    valHistTensor = torch.tensor(itemVectors[valHistSafe], dtype=torch.float32).to(device)
    valMaskTensor = torch.tensor(tfHistory >= 0, dtype=torch.bool).to(device)
    valBiasTensor = torch.tensor(itemBiases[tfCandidates], dtype=torch.float32).to(device)
    valNullTensor = torch.tensor(userNullBiases[tfUsers][:, None], dtype=torch.float32).to(device)
    
    # Prepare full fit arrays
    print("\nExtracting Features Across All 490,420 Training Fit Events...")
    fitStartTime = time.time()
    fitUsers = trainData["e" + chr(95) + "user"][fitIndices]
    fitCandidates = trainData["r" + chr(95) + "item"].reshape(-1, 10)[fitIndices]
    fitHistory = trainData["e" + chr(95) + "hitem"][fitIndices]
    fitLabels = trainData["r" + chr(95) + "click"].reshape(-1, 10)[fitIndices]
    
    # Target choice class: 0-9 for clicked candidate, 10 for outside null alternative
    fitTargetClass = np.where(fitLabels.sum(axis=1) > 0, fitLabels.argmax(axis=1), 10)
    
    scFit = np.einsum("ed,ecd->ec", userVectors[fitUsers], itemVectors[fitCandidates]) + itemBiases[fitCandidates]
    maxSimFit, top3SimFit, recSimFit, meanSimFit = extractTargetAttentionFeatures(fitCandidates, fitHistory, itemVectors)
    marginFit, rankFit, margin2Fit, softmaxFit = extractSlateContextFeatures(scFit)
    
    fitExtraFeatures = np.stack([
        maxSimFit, top3SimFit, recSimFit, meanSimFit,
        marginFit, rankFit / 9.0, margin2Fit, softmaxFit
    ], axis=-1)
    print(f"Features ready in {time.time() - fitStartTime:.2f}s ({fitExtraFeatures.nbytes / 1e6:.1f} MB)")
    
    # Initialize model
    model = DeepInterestSlateTransformer(
        latentDim=latentDim,
        attentionHidden=32,
        slateHidden=32,
        numFeatures=8
    ).to(device)
    
    totalEpochs = 20
    batchSize = 4096
    numBatches = int(np.ceil(numFitEvents / batchSize))
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=totalEpochs, eta_min=1e-4)
    
    bestValAuc = baselineAuc
    saveModelPath = "src/deepInterestSlateTransformer/distnModel.pt"
    
    print(f"\n=================================================================")
    print(f"Starting {totalEpochs} Full-Data Epochs ({numBatches} batches per epoch)")
    print(f"Batch Size: {batchSize:,} events ({batchSize * 10:,} candidate rows per step)")
    print("=================================================================\n")
    
    for epoch in range(totalEpochs):
        epochStartTime = time.time()
        model.train()
        perm = np.random.permutation(numFitEvents)
        totalLoss = 0.0
        
        for b in range(numBatches):
            startIdx = b * batchSize
            endIdx = min((b + 1) * batchSize, numFitEvents)
            batchIdx = perm[startIdx:endIdx]
            
            bUsers = torch.tensor(userVectors[fitUsers[batchIdx]], dtype=torch.float32).to(device)
            bCands = torch.tensor(itemVectors[fitCandidates[batchIdx]], dtype=torch.float32).to(device)
            
            bHistRaw = fitHistory[batchIdx]
            bHistSafe = np.where(bHistRaw >= 0, bHistRaw, 0)
            bHist = torch.tensor(itemVectors[bHistSafe], dtype=torch.float32).to(device)
            bMask = torch.tensor(bHistRaw >= 0, dtype=torch.bool).to(device)
            
            bBiases = torch.tensor(itemBiases[fitCandidates[batchIdx]], dtype=torch.float32).to(device)
            bNull = torch.tensor(userNullBiases[fitUsers[batchIdx]][:, None], dtype=torch.float32).to(device)
            bExtra = torch.tensor(fitExtraFeatures[batchIdx], dtype=torch.float32).to(device)
            bTargets = torch.tensor(fitTargetClass[batchIdx], dtype=torch.long).to(device)
            
            optimizer.zero_grad()
            candScores, nullScore = model(bUsers, bCands, bHist, bMask, bBiases, bNull, bExtra)
            
            allChoiceLogits = torch.cat([candScores, nullScore.unsqueeze(-1)], dim=-1)
            choiceLoss = F.cross_entropy(allChoiceLogits, bTargets)
            
            # Auxiliary Pairwise Margin Ranking loss on clicked events
            clickMask = bTargets < 10
            if clickMask.any():
                clickedIdx = bTargets[clickMask]
                posScores = candScores[clickMask].gather(1, clickedIdx.unsqueeze(-1))
                marginDifferences = 1.0 - (posScores - candScores[clickMask])
                pairwiseLoss = F.relu(marginDifferences).mean()
                totalBatchLoss = choiceLoss + 0.30 * pairwiseLoss
            else:
                totalBatchLoss = choiceLoss
                
            totalBatchLoss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            totalLoss += float(totalBatchLoss.item())
            
        scheduler.step()
        
        # Validation Evaluation on Cutoff tf
        model.eval()
        with torch.no_grad():
            valCandScores, valNullScore = model(
                valUserTensor, valCandTensor, valHistTensor, valMaskTensor,
                valBiasTensor, valNullTensor, valExtraTensor
            )
            valLogits = torch.cat([valCandScores, valNullScore.unsqueeze(-1)], dim=-1)
            valProbs = F.softmax(valLogits, dim=-1)[:, :10].cpu().numpy()
            valAuc = rocAucScore(tfFlatLabels, valProbs.ravel())
            
        epochTime = time.time() - epochStartTime
        currentLr = scheduler.get_last_lr()[0]
        isNewBest = valAuc > bestValAuc
        marker = " [NEW BEST]" if isNewBest else ""
        
        print(f"Epoch {epoch + 1:2d}/{totalEpochs}: Loss = {totalLoss / numBatches:.4f} | LR = {currentLr:.5f} | Val tf AUC = {valAuc:.6f} | Delta = {valAuc - baselineAuc:+.6f}{marker} ({epochTime:.1f}s)")
        
        if isNewBest:
            bestValAuc = valAuc
            torch.save(model.state_dict(), saveModelPath)
            
    print(f"\nTraining Complete in {time.time() - overallStartTime:.1f} seconds!")
    print(f"Peak Cutoff Validation AUC: {bestValAuc:.6f} (Gain over baseline: +{bestValAuc - baselineAuc:.6f})")

if __name__ == "__main__":
    runFullDataTrainingAndEvaluation()
