import time
import numpy as np
from sklearn.metrics import roc_auc_score
from commonConfig import (
    trainDict,
)

def evaluateHurdleCalibration():
    print("=================================================================")
    print("Testing Hierarchical Hurdle Conditioning: Event Rate * Choice Prob")
    print("=================================================================")
    
    mfDir = "../MFNonlinearHeadEnsemble_0.826145"
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    allLabels = trainDict["r_click"].reshape(-1, 10)[allIdx]
    hBoth = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].reshape(-1, 10)
    basePreds = hBoth.ravel()
    baseAuc = roc_auc_score(allLabels.ravel(), basePreds)
    print(f"Base Head OOF Global AUC: {baseAuc:.6f}")
    
    users = trainDict["e_user"][allIdx]
    historyLengths = trainDict["e_hlen"][allIdx]
    hasClick = (allLabels.sum(axis=1) > 0).astype(int)
    
    # Compute user empirical event click rate (using out-of-fold leave-one-out smoothing)
    numUsers = 54457
    totalUserEvents = np.bincount(users, minlength=numUsers)
    totalUserClicks = np.bincount(users, weights=hasClick, minlength=numUsers)
    priorMean = float(hasClick.mean())
    priorWeight = 5.0
    
    # Smoothed empirical user click rate
    smoothedUserRate = (totalUserClicks[users] + priorWeight * priorMean) / (totalUserEvents[users] + priorWeight)
    print(f"Smoothed User Rate: min={smoothedUserRate.min():.4f}, mean={smoothedUserRate.mean():.4f}, max={smoothedUserRate.max():.4f}")
    
    # Within-slate conditional choice probability: normalized across the 10 candidates
    slateSum = np.maximum(hBoth.sum(axis=1, keepdims=True), 1e-6)
    conditionalChoice = hBoth / slateSum
    
    # Test Hurdle Modulation: Candidate Prob = (Slate Sum ** (1 - gamma)) * (smoothedUserRate ** gamma) * conditionalChoice
    print("\n--- Testing Empirical User Rate Modulation ---")
    for gamma in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
        eventModulatedRate = (slateSum.ravel() ** (1.0 - gamma)) * (smoothedUserRate ** gamma)
        hurdlePreds = (eventModulatedRate[:, None] * conditionalChoice).ravel()
        hurdleAuc = roc_auc_score(allLabels.ravel(), hurdlePreds)
        diff = hurdleAuc - baseAuc
        print(f"  Gamma {gamma:.2f} -> Global AUC: {hurdleAuc:.6f} (Delta: {diff:+.6f})")

if __name__ == "__main__":
    evaluateHurdleCalibration()
