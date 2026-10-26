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

def evaluateCandidateBlend():
    mfDir = os.path.join(projectRoot, "src/MFNonlinearHeadEnsemble_0.826145")
    
    # 1. Load Champion V9 Components
    stackV6 = pd.read_csv(os.path.join(mfDir, "submission_v6.csv"), dtype={"rowid": str})["predicted_probability"].values
    headxW7 = np.load(os.path.join(mfDir, "headx_W7.npy")).ravel()
    e2eW7 = np.load(os.path.join(mfDir, "e2e_W7.npy")).ravel()
    
    v7 = 0.5 * stackV6 + 0.5 * headxW7
    v8 = 0.75 * v7 + 0.25 * e2eW7
    
    headbBothW7 = np.load(os.path.join(mfDir, "headb_both_W7.npy")).ravel()
    stackBothW7 = np.load(os.path.join(mfDir, "stackboth_W7.npy")).ravel()
    headxBothW7 = np.load(os.path.join(mfDir, "headxboth_W7.npy")).ravel()
    e2eBothW7 = np.load(os.path.join(mfDir, "e2eboth_W7.npy")).ravel()
    
    bothBase = (headbBothW7 + stackBothW7 + headxBothW7 + e2eBothW7) / 4.0
    championV9 = 0.35 * v8 + 0.65 * bothBase
    print(f"Champion V9 Baseline: mean={championV9.mean():.6f}, std={championV9.std():.6f}")
    
    # 2. Load Direct Tri-Base Choice Heads
    h1Test = np.load(os.path.join(mfDir, "headoof2_w7.npz"))["test"].ravel()
    h2Test = np.load(os.path.join(mfDir, "headoofcos_w7.npz"))["test"].ravel()
    h3Test = np.load(os.path.join(mfDir, "headoofboth_w7.npz"))["test"].ravel()
    
    triBaseHead = (0.25 * h1Test + 0.25 * h2Test + 0.50 * h3Test)
    print(f"Tri-Base Choice Head: mean={triBaseHead.mean():.6f}, std={triBaseHead.std():.6f}")
    
    # 3. Compute Enhanced Markov Transition Boost
    transitionCounts, itemOutDegrees = buildMarkovTransitionMatrix()
    markovScores = computeEvaluationMarkovProbabilities(transitionCounts, itemOutDegrees, smoothingAlpha=5.0)
    
    # 4. Synthesize Unified Super-Ensemble
    # Blend: 60% Champion V9 + 40% Tri-Base Head + 15% Markov Transition Boost
    fusedModels = 0.60 * championV9 + 0.40 * triBaseHead
    finalPredictions = np.clip(fusedModels + 0.15 * markovScores, 0.0, 1.0)
    
    print(f"\nFinal Super-Ensemble:")
    print(f"  Mean: {finalPredictions.mean():.6f}")
    print(f"  Std:  {finalPredictions.std():.6f}")
    print(f"  Min:  {finalPredictions.min():.6f}")
    print(f"  Max:  {finalPredictions.max():.6f}")
    print(f"  Correlation with Champion V9: {np.corrcoef(championV9, finalPredictions)[0, 1]:.5f}")

if __name__ == "__main__":
    evaluateCandidateBlend()
