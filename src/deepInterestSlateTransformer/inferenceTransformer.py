import time
import numpy as np
import torch
import pandas as pd
from featureEngineering import extractTargetAttentionFeatures, extractSlateContextFeatures
from slateTransformerModel import DeepInterestSlateTransformer

def computeTransformerEvaluationProbabilities():
    """
    Computes slate-level choice probabilities on the competition evaluation set (data/eval.npz)
    using the 20-epoch trained Deep Interest Slate Transformer.
    """
    startTime = time.time()
    print("=================================================================")
    print("Running Full Inference on 52,939 Evaluation Events (529,390 Rows)")
    print("Model: 20-Epoch Deep Interest Slate Transformer (Apple Silicon MPS)")
    print("=================================================================")
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Active Device: {device}")
    
    # 1. Load evaluation data
    evalData = np.load("data/eval.npz")
    evalUsers = evalData["e" + chr(95) + "user"]
    evalCandidates = evalData["r" + chr(95) + "item"].reshape(-1, 10)
    evalHistory = evalData["e" + chr(95) + "hitem"]
    numEvents = len(evalUsers)
    print(f"Evaluation events loaded: {numEvents:,} ({numEvents * 10:,} rows)")
    
    # 2. Load foundational representations
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    baseWeights = torch.load(f"{mfDir}/mfm_c7_s0.pt", map_location="cpu")
    itemVectors = baseWeights["V"].numpy()
    userVectors = baseWeights["U"].numpy()
    itemBiases = baseWeights["bi"].numpy()
    userNullBiases = baseWeights["nb"].numpy()
    latentDim = itemVectors.shape[1]
    
    # 3. Compute evaluation features
    print("Extracting attention and competitive slate features...")
    featStartTime = time.time()
    scEval = np.einsum("ed,ecd->ec", userVectors[evalUsers], itemVectors[evalCandidates]) + itemBiases[evalCandidates]
    maxSimEval, top3SimEval, recSimEval, meanSimEval = extractTargetAttentionFeatures(evalCandidates, evalHistory, itemVectors)
    marginEval, rankEval, margin2Eval, softmaxEval = extractSlateContextFeatures(scEval)
    
    evalExtraFeatures = np.stack([
        maxSimEval, top3SimEval, recSimEval, meanSimEval,
        marginEval, rankEval / 9.0, margin2Eval, softmaxEval
    ], axis=-1)
    print(f"Features ready in {time.time() - featStartTime:.2f}s ({evalExtraFeatures.nbytes / 1e6:.1f} MB)")
    
    # 4. Load trained model checkpoint
    modelPath = "src/deepInterestSlateTransformer/distnModel.pt"
    model = DeepInterestSlateTransformer(
        latentDim=latentDim,
        attentionHidden=32,
        slateHidden=32,
        numFeatures=8
    ).to(device)
    model.load_state_dict(torch.load(modelPath, map_location=device))
    model.eval()
    print("Model checkpoint loaded successfully.")
    
    # 5. Batched Inference
    batchSize = 4096
    numBatches = int(np.ceil(numEvents / batchSize))
    allProbabilities = []
    
    with torch.no_grad():
        for batchIdx in range(numBatches):
            startIdx = batchIdx * batchSize
            endIdx = min(startIdx + batchSize, numEvents)
            
            bUsers = evalUsers[startIdx:endIdx]
            bCands = evalCandidates[startIdx:endIdx]
            bHist = evalHistory[startIdx:endIdx]
            bExtra = evalExtraFeatures[startIdx:endIdx]
            
            userTensor = torch.tensor(userVectors[bUsers], dtype=torch.float32).to(device)
            candTensor = torch.tensor(itemVectors[bCands], dtype=torch.float32).to(device)
            
            histSafe = np.where(bHist >= 0, bHist, 0)
            histTensor = torch.tensor(itemVectors[histSafe], dtype=torch.float32).to(device)
            maskTensor = torch.tensor(bHist >= 0, dtype=torch.bool).to(device)
            biasTensor = torch.tensor(itemBiases[bCands], dtype=torch.float32).to(device)
            nullTensor = torch.tensor(userNullBiases[bUsers][:, None], dtype=torch.float32).to(device)
            extraTensor = torch.tensor(bExtra, dtype=torch.float32).to(device)
            
            finalLogits, nullLogit = model(
                userTensor, candTensor, histTensor, maskTensor,
                biasTensor, nullTensor, extraTensor
            )
            
            # Full 11-way discrete choice softmax including outside null option
            fullLogits = torch.cat([finalLogits, nullLogit.unsqueeze(-1)], dim=-1)
            batchProbs = torch.softmax(fullLogits, dim=-1)[:, :10]
            allProbabilities.append(batchProbs.cpu().numpy())
            
    transformerProbs = np.concatenate(allProbabilities, axis=0).ravel()
    np.save("src/deepInterestSlateTransformer/distnEvalProbs.npy", transformerProbs)
    print(f"\nInference complete in {time.time() - startTime:.2f}s!")
    print(f"Predictions shape: {transformerProbs.shape}")
    print(f"Probabilities summary: mean = {transformerProbs.mean():.6f}, std = {transformerProbs.std():.6f}, min = {transformerProbs.min():.6f}, max = {transformerProbs.max():.6f}")
    
    # 6. Compare with baseline v9
    stackV6 = pd.read_csv(f"{mfDir}/submission" + chr(95) + "v6.csv", dtype={"rowid": str})["predicted" + chr(95) + "probability"].values
    headx1 = np.load(f"{mfDir}/headx" + chr(95) + "W7.npy").ravel()
    e2e1 = np.load(f"{mfDir}/e2e" + chr(95) + "W7.npy").ravel()
    stackBoth = np.load(f"{mfDir}/stackboth" + chr(95) + "W7.npy").ravel()
    headx3 = np.load(f"{mfDir}/headxboth" + chr(95) + "W7.npy").ravel()
    e2e3 = np.load(f"{mfDir}/e2eboth" + chr(95) + "W7.npy").ravel()
    headb3 = np.load(f"{mfDir}/headb" + chr(95) + "both" + chr(95) + "W7.npy").ravel()
    
    v7 = 0.50 * stackV6 + 0.50 * headx1
    v8 = 0.75 * v7 + 0.25 * e2e1
    both = (stackBoth + headx3 + e2e3 + headb3) / 4.0
    v9 = 0.35 * v8 + 0.65 * both
    
    corr = np.corrcoef(transformerProbs, v9)[0, 1]
    print(f"Correlation with Champion V9: {corr:.6f}")
    
    return transformerProbs

if __name__ == "__main__":
    computeTransformerEvaluationProbabilities()
