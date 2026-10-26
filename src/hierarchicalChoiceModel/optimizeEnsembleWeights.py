import time
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
from commonConfig import (
    trainDict,
)

def findOptimalOofWeights():
    print("=================================================================")
    print("Finding Exact Optimal Ensemble Weights across All Base Models")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "../MFNonlinearHeadEnsemble_0.826145"
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    allLabels = trainDict["r_click"].reshape(-1, 10)[allIdx].ravel()
    
    # 1. Base 1 OOF models
    h1Oof = np.load(f"{mfDir}/headoof2_w7.npz")["hp"].ravel()
    # 2. Base 2 OOF models
    h2Oof = np.load(f"{mfDir}/headoofcos_w7.npz")["hp"].ravel()
    # 3. Base 3 OOF models
    h3Oof = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].ravel()
    
    # Check individual AUCs
    print(f"Base 1 Head OOF AUC: {roc_auc_score(allLabels, h1Oof):.6f}")
    print(f"Base 2 Head OOF AUC: {roc_auc_score(allLabels, h2Oof):.6f}")
    print(f"Base 3 Head OOF AUC: {roc_auc_score(allLabels, h3Oof):.6f}")
    
    # Optimize weights on a sample (100,000 rows) for speed, then test on full 6.8M rows
    sampleIndices = np.random.RandomState(42).choice(len(allLabels), size=200000, replace=False)
    ySample = allLabels[sampleIndices]
    
    m1Sample = h1Oof[sampleIndices]
    m2Sample = h2Oof[sampleIndices]
    m3Sample = h3Oof[sampleIndices]
    
    def lossFunc(weights):
        w = np.maximum(weights, 0)
        w = w / w.sum()
        blend = w[0] * m1Sample + w[1] * m2Sample + w[2] * m3Sample
        # Negative AUC
        return -roc_auc_score(ySample, blend)
        
    res = minimize(lossFunc, [0.33, 0.33, 0.34], method="Nelder-Mead")
    optW = np.maximum(res.x, 0)
    optW = optW / optW.sum()
    print(f"\nOptimal Weights: Base1={optW[0]:.4f}, Base2={optW[1]:.4f}, Base3={optW[2]:.4f}")
    
    fullBlend = optW[0] * h1Oof + optW[1] * h2Oof + optW[2] * h3Oof
    fullAuc = roc_auc_score(allLabels, fullBlend)
    print(f"Full OOF AUC with Optimal Weights: {fullAuc:.6f}")

if __name__ == "__main__":
    findOptimalOofWeights()
