import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score as rocAucScore
from slateTransformerModel import DeepInterestSlateTransformer
from featureEngineering import (
    extractTargetAttentionFeatures,
    extractSlateContextFeatures,
    extractRepeatAndRecencyFeatures
)

def runTrainingAndEvaluation():
    print("=================================================================")
    print("Training Deep Interest Slate Transformer Network (DISTN)")
    print("Hardware: Apple Silicon MPS / PyTorch Accelerated")
    print("=================================================================")
    startTime = time.time()
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Active Compute Device: {device}")
    
    trainData = np.load("data/train.npz")
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    
    # Load foundational representations
    baseWeights = torch.load(f"{mfDir}/mfm_c7_s0.pt")
    itemVectors = baseWeights["V"].numpy()
    userVectors = baseWeights["U"].numpy()
    itemBiases = baseWeights["bi"].numpy()
    userNullBiases = baseWeights["nb"].numpy()
    
    latentDim = itemVectors.shape[1]
    
    # Temporal Split: Days 0-4 Fit, Day 5+ Test (tf: first event per user)
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (trainData["e_ts"] - baseTimestamp) // secondsInDay
    cutoffDay = 5
    
    fitIndices = np.flatnonzero(days < cutoffDay)
    testIndices = np.flatnonzero(days >= cutoffDay)
    testUsers = trainData["e_user"][testIndices]
    uniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    tf = testIndices[np.sort(firstIndices)]
    
    print(f"Fit events (Days 0-4): {len(fitIndices):,}")
    print(f"Validation events (tf): {len(tf):,}")
    
    # Prepare validation arrays
    tfUsers = trainData["e_user"][tf]
    tfCandidates = trainData["r_item"].reshape(-1, 10)[tf]
    tfHistory = trainData["e_hitem"][tf]
    tfLabels = trainData["r_click"].reshape(-1, 10)[tf]
    tfFlatLabels = tfLabels.ravel()
    
    # Baseline Choice AUC on tf
    scTf = np.einsum("ed,ecd->ec", userVectors[tfUsers], itemVectors[tfCandidates]) + itemBiases[tfCandidates]
    nullLogitsTf = userNullBiases[tfUsers][:, None]
    logitsTf = np.concatenate([scTf, nullLogitsTf], 1)
    logitsTf -= logitsTf.max(1, keepdims=True)
    baseProbsTf = (np.exp(logitsTf) / np.exp(logitsTf).sum(1, keepdims=True))[:, :10]
    baselineAuc = rocAucScore(tfFlatLabels, baseProbsTf.ravel())
    print(f"Baseline Choice AUC on Cutoff tf: {baselineAuc:.6f}")
    
    # Initialize DISTN model
    model = DeepInterestSlateTransformer(
        latentDim=latentDim,
        attentionHidden=32,
        slateHidden=32,
        numFeatures=8
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)
    
    # Pre-extract validation features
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
    
    # Training Loop on random sample of 120,000 fit events
    print("\nStarting Training of Deep Interest Slate Transformer...")
    sampleFit = np.random.RandomState(42).choice(fitIndices, 120000, replace=False)
    batchSize = 2048
    numBatches = len(sampleFit) // batchSize
    
    fitUsers = trainData["e_user"][sampleFit]
    fitCandidates = trainData["r_item"].reshape(-1, 10)[sampleFit]
    fitHistory = trainData["e_hitem"][sampleFit]
    fitLabels = trainData["r_click"].reshape(-1, 10)[sampleFit]
    
    # Target choice labels: 0-9 for clicked candidate, 10 for null choice
    fitTargetClass = np.where(fitLabels.sum(axis=1) > 0, fitLabels.argmax(axis=1), 10)
    
    # Precompute fit features
    scFit = np.einsum("ed,ecd->ec", userVectors[fitUsers], itemVectors[fitCandidates]) + itemBiases[fitCandidates]
    maxSimFit, top3SimFit, recSimFit, meanSimFit = extractTargetAttentionFeatures(fitCandidates, fitHistory, itemVectors)
    marginFit, rankFit, margin2Fit, softmaxFit = extractSlateContextFeatures(scFit)
    
    fitExtraFeatures = np.stack([
        maxSimFit, top3SimFit, recSimFit, meanSimFit,
        marginFit, rankFit / 9.0, margin2Fit, softmaxFit
    ], axis=-1)
    
    bestValAuc = baselineAuc
    
    for epoch in range(6):
        epochStartTime = time.time()
        model.train()
        perm = np.random.permutation(len(sampleFit))
        totalLoss = 0.0
        
        for b in range(numBatches):
            batchIdx = perm[b * batchSize:(b + 1) * batchSize]
            
            bUsers = torch.tensor(userVectors[fitUsers[batchIdx]], dtype=torch.float32).to(device)
            bCands = torch.tensor(itemVectors[fitCandidates[batchIdx]], dtype=torch.float32).to(device)
            
            bHistSafe = np.where(fitHistory[batchIdx] >= 0, fitHistory[batchIdx], 0)
            bHist = torch.tensor(itemVectors[bHistSafe], dtype=torch.float32).to(device)
            bMask = torch.tensor(fitHistory[batchIdx] >= 0, dtype=torch.bool).to(device)
            
            bBiases = torch.tensor(itemBiases[fitCandidates[batchIdx]], dtype=torch.float32).to(device)
            bNull = torch.tensor(userNullBiases[fitUsers[batchIdx]][:, None], dtype=torch.float32).to(device)
            bExtra = torch.tensor(fitExtraFeatures[batchIdx], dtype=torch.float32).to(device)
            bTargets = torch.tensor(fitTargetClass[batchIdx], dtype=torch.long).to(device)
            
            optimizer.zero_grad()
            candScores, nullScore = model(bUsers, bCands, bHist, bMask, bBiases, bNull, bExtra)
            
            allChoiceLogits = torch.cat([candScores, nullScore.unsqueeze(-1)], dim=-1)
            loss = F.cross_entropy(allChoiceLogits, bTargets)
            loss.backward()
            optimizer.step()
            
            totalLoss += float(loss.item())
            
        # Validation evaluation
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
        print(f"Epoch {epoch + 1}/6: Loss = {totalLoss / numBatches:.4f} | Val tf AUC = {valAuc:.6f} | Delta = {valAuc - baselineAuc:+.6f} ({epochTime:.1f}s)")
        
        if valAuc > bestValAuc:
            bestValAuc = valAuc
            torch.save(model.state_dict(), "src/deepInterestSlateTransformer/distnModel.pt")
            
    print(f"\nTraining Complete! Peak Cutoff Validation AUC: {bestValAuc:.6f} (Gain: +{bestValAuc - baselineAuc:.6f})")

if __name__ == "__main__":
    runTrainingAndEvaluation()
