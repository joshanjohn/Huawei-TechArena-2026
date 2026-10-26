import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score as rocAucScore

def evaluateAttentionAndCalibratedEnsemble():
    print("=================================================================")
    print("Testing Deep Item-History Attention + Calibrated Foundation")
    print("=================================================================")
    startTime = time.time()
    
    mfDir = "src/MFNonlinearHeadEnsemble_0.826145"
    trainData = np.load("data/train.npz")
    
    # Check on Day 5 cutoff tf benchmark
    baseTimestamp = 1737331200
    secondsInDay = 86400
    days = (trainData["e_ts"] - baseTimestamp) // secondsInDay
    cutoffDay = 5
    testIndices = np.flatnonzero(days >= cutoffDay)
    testUsers = trainData["e_user"][testIndices]
    uniqueUsers, firstIndices = np.unique(testUsers, return_index=True)
    tf = testIndices[np.sort(firstIndices)]
    
    P = torch.load(f"{mfDir}/mfboth_c5.pt")
    V = P["V"].numpy()
    U = P["U"].numpy()
    bi = P["bi"].numpy()
    nb = P["nb"].numpy()
    cand = trainData["r_item"].reshape(-1, 10)[tf]
    user = trainData["e_user"][tf]
    
    sc = np.einsum("ed,ecd->ec", U[user], V[cand]) + bi[cand]
    nullLogit = nb[user][:, None]
    logits = np.concatenate([sc, nullLogit], 1)
    logits -= logits.max(1, keepdims=True)
    probs = (np.exp(logits) / np.exp(logits).sum(1, keepdims=True))[:, :10]
    
    labels = trainData["r_click"].reshape(-1, 10)[tf].ravel()
    basePred = probs.ravel()
    baseAuc = rocAucScore(labels, basePred)
    print(f"Base Cutoff AUC: {baseAuc:.6f}")
    
    Vnorm = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    hist = trainData["e_hitem"][tf]
    mask = hist >= 0
    
    maxSim = np.zeros((len(tf), 10), dtype=np.float32)
    top3Sim = np.zeros((len(tf), 10), dtype=np.float32)
    
    for i in range(len(tf)):
        if mask[i].any():
            hVecs = Vnorm[hist[i, mask[i]]]
            cVecs = Vnorm[cand[i]]
            sims = cVecs @ hVecs.T
            maxSim[i] = sims.max(axis=1)
            if sims.shape[1] >= 3:
                top3Sim[i] = np.partition(sims, -3, axis=1)[:, -3:].mean(axis=1)
            else:
                top3Sim[i] = sims.mean(axis=1)
                
    flatMax = maxSim.ravel()
    flatTop3 = top3Sim.ravel()
    
    print("\n--- Testing Attention Sim Weights on Cutoff Benchmark ---")
    for wMax in [0.01, 0.015, 0.02, 0.025, 0.03]:
        for wTop3 in [0.0, 0.01, 0.02]:
            blend = basePred + wMax * flatMax + wTop3 * flatTop3
            auc = rocAucScore(labels, blend)
            print(f"  wMax: {wMax:.3f}, wTop3: {wTop3:.3f} -> AUC: {auc:.6f} (Delta: {auc - baseAuc:+.6f})")

if __name__ == "__main__":
    evaluateAttentionAndCalibratedEnsemble()
