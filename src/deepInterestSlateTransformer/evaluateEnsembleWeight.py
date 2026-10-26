import numpy as np
import torch
from sklearn.metrics import roc_auc_score as rocAucScore
from slateTransformerModel import DeepInterestSlateTransformer
from featureEngineering import extractTargetAttentionFeatures, extractSlateContextFeatures

def evaluateOptimalEnsembleWeight():
    """
    Evaluates the optimal blending weight between foundational representations and
    the 20-epoch Deep Interest Slate Transformer on the Day 5 cutoff validation benchmark (tf).
    """
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    trainData = np.load("data/train.npz")
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    
    baseWeights = torch.load(f"{mfDir}/mfm_c7_s0.pt", map_location="cpu")
    itemVectors = baseWeights["V"].numpy()
    userVectors = baseWeights["U"].numpy()
    itemBiases = baseWeights["bi"].numpy()
    userNullBiases = baseWeights["nb"].numpy()
    latentDim = itemVectors.shape[1]
    
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (trainData["e" + chr(95) + "ts"] - baseTimestamp) // secondsInDay
    testIndices = np.flatnonzero(days >= 5)
    testUsers = trainData["e" + chr(95) + "user"][testIndices]
    unusedUniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    tf = testIndices[np.sort(firstIndices)]
    
    tfUsers = trainData["e" + chr(95) + "user"][tf]
    tfCandidates = trainData["r" + chr(95) + "item"].reshape(-1, 10)[tf]
    tfHistory = trainData["e" + chr(95) + "hitem"][tf]
    tfLabels = trainData["r" + chr(95) + "click"].reshape(-1, 10)[tf]
    tfFlatLabels = tfLabels.ravel()
    
    # Baseline Foundation Probs
    scTf = np.einsum("ed,ecd->ec", userVectors[tfUsers], itemVectors[tfCandidates]) + itemBiases[tfCandidates]
    nullLogitsTf = userNullBiases[tfUsers][:, None]
    logitsTf = np.concatenate([scTf, nullLogitsTf], 1)
    logitsTf -= logitsTf.max(1, keepdims=True)
    baseProbsTf = (np.exp(logitsTf) / np.exp(logitsTf).sum(1, keepdims=True))[:, :10].ravel()
    
    baseAuc = rocAucScore(tfFlatLabels, baseProbsTf)
    print(f"Base Foundation Validation AUC: {baseAuc:.6f}")
    
    # Load Transformer Model
    model = DeepInterestSlateTransformer(
        latentDim=latentDim,
        attentionHidden=32,
        slateHidden=32,
        numFeatures=8
    ).to(device)
    model.load_state_dict(torch.load("src/deepInterestSlateTransformer/distnModel.pt", map_location=device))
    model.eval()
    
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
    
    with torch.no_grad():
        finalLogits, unusedInternalState = model(
            valUserTensor, valCandTensor, valHistTensor, valMaskTensor,
            valBiasTensor, valNullTensor, valExtraTensor
        )
        transProbsTf = torch.softmax(finalLogits, dim=-1)[:, :10].cpu().numpy().ravel()
        
    transAuc = rocAucScore(tfFlatLabels, transProbsTf)
    print(f"Deep Transformer Validation AUC: {transAuc:.6f}")
    
    bestAlpha = 0.0
    bestAuc = 0.0
    print("\nEvaluating Ensemble Weights alpha * Transformer + (1 - alpha) * Base:")
    for alphaInt in range(0, 105, 5):
        alpha = alphaInt / 100.0
        blendedProbs = alpha * transProbsTf + (1.0 - alpha) * baseProbsTf
        blendAuc = rocAucScore(tfFlatLabels, blendedProbs)
        print(f"  alpha = {alpha:.2f}: AUC = {blendAuc:.6f}")
        if blendAuc > bestAuc:
            bestAuc = blendAuc
            bestAlpha = alpha
            
    print(f"\nOptimal Ensemble: alpha = {bestAlpha:.2f} with Peak AUC = {bestAuc:.6f}")
    return bestAlpha, bestAuc

if __name__ == "__main__":
    evaluateOptimalEnsembleWeight()
