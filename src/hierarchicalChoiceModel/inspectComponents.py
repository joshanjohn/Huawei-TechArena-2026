import os
import numpy as np
import pandas as pd
from commonConfig import (
    projectRoot,
    evalRowIdsPath,
    totalEvalRows,
)
from markovTransitionEngine import (
    buildMarkovTransitionMatrix,
    computeEvaluationMarkovProbabilities,
)

def inspectEnsembleComponents():
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    print("Loading multi base model predictions...")
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = np.load(os.path.join(mfDir, "headx_W7.npy")).ravel()
    e2eW7 = np.load(os.path.join(mfDir, "e2e_W7.npy")).ravel()
    
    headbBothW7 = np.load(os.path.join(mfDir, "headb_both_W7.npy")).ravel()
    stackBothW7 = np.load(os.path.join(mfDir, "stackboth_W7.npy")).ravel()
    headxBothW7 = np.load(os.path.join(mfDir, "headxboth_W7.npy")).ravel()
    e2eBothW7 = np.load(os.path.join(mfDir, "e2eboth_W7.npy")).ravel()
    
    # Compute v7, v8, both, v9
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    both = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    v9 = 0.35 * v8 + 0.65 * both
    
    print(f"Stack V6: mean={stackV6.mean():.6f}, std={stackV6.std():.6f}")
    print(f"Headx W7: mean={headxW7.mean():.6f}, std={headxW7.std():.6f}")
    print(f"E2e W7: mean={e2eW7.mean():.6f}, std={e2eW7.std():.6f}")
    print(f"Both Base: mean={both.mean():.6f}, std={both.std():.6f}")
    print(f"Champion V9: mean={v9.mean():.6f}, std={v9.std():.6f}")
    
    # Load LightGBM slate ranker
    lgbPath = os.path.join(projectRoot, "src/lightGbmSubmission.csv")
    lgbPreds = pd.read_csv(lgbPath)["predicted_probability"].values
    print(f"GBDT Ranker: mean={lgbPreds.mean():.6f}, std={lgbPreds.std():.6f}")
    
    # Load Markov Sequential Transition Scores
    transitionCounts, itemOutDegrees = buildMarkovTransitionMatrix()
    markovScores = computeEvaluationMarkovProbabilities(transitionCounts, itemOutDegrees)
    
    print("\nPairwise Correlations with Champion V9:")
    print(f"  Corr(V9, Stack V6)     = {np.corrcoef(v9, stackV6)[0, 1]:.4f}")
    print(f"  Corr(V9, Both Base)    = {np.corrcoef(v9, both)[0, 1]:.4f}")
    print(f"  Corr(V9, GBDT Ranker)  = {np.corrcoef(v9, lgbPreds)[0, 1]:.4f}")
    print(f"  Corr(V9, Markov Score) = {np.corrcoef(v9, markovScores)[0, 1]:.4f}")

if __name__ == "__main__":
    inspectEnsembleComponents()
