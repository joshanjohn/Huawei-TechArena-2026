import time
import numpy as np
from sklearn.metrics import roc_auc_score
from commonConfig import (
    trainDict,
)

def evaluateWithinAndAcrossEventAuc():
    print("=================================================================")
    print("Inspecting Within-Slate AUC vs Across-Slate Event AUC")
    print("=================================================================")
    
    mfDir = "../MFNonlinearHeadEnsemble_0.826145"
    idxs = [np.load(f"{mfDir}/oof_w7_f{k}.npz")["idx"] for k in range(5)]
    allIdx = np.concatenate(idxs)
    
    allLabels = trainDict["r_click"].reshape(-1, 10)[allIdx]
    hBoth = np.load(f"{mfDir}/headoofboth_w7.npz")["hp"].reshape(-1, 10)
    
    # 1. Global ROC AUC
    globalAuc = roc_auc_score(allLabels.ravel(), hBoth.ravel())
    print(f"Global ROC AUC: {globalAuc:.6f}")
    
    # 2. Within-Event Slate AUC (average AUC within slates that had a click)
    hasClick = allLabels.sum(axis=1) > 0
    withinAucs = []
    for l, p in zip(allLabels[hasClick][:5000], hBoth[hasClick][:5000]):
        withinAucs.append(roc_auc_score(l, p))
    print(f"Within-Event Choice AUC (when clicked): {np.mean(withinAucs):.6f}")
    
    # 3. Across-Event Click Propensity AUC (Event has click vs no click)
    eventHasClick = hasClick.astype(int)
    eventPredictedMax = hBoth.max(axis=1)
    eventPredictedSum = hBoth.sum(axis=1)
    
    aucEventMax = roc_auc_score(eventHasClick, eventPredictedMax)
    aucEventSum = roc_auc_score(eventHasClick, eventPredictedSum)
    print(f"Across-Event Detection AUC (via Slate Max): {aucEventMax:.6f}")
    print(f"Across-Event Detection AUC (via Slate Sum): {aucEventSum:.6f}")

if __name__ == "__main__":
    evaluateWithinAndAcrossEventAuc()
