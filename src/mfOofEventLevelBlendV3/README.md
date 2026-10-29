# mfOofEventLevelBlendV3

GPU-accelerated Slate Choice Network and 6-model hierarchical stacker with choice-consistent event propensity for TechArena 2026 Phase 1 Recommendation Challenge.

## Quick Summary
- **Apple Silicon GPU Acceleration**: Trains a PyTorch Slate Choice Network with intra-slate cross-candidate attention on Apple Silicon GPU (`mps`) in 30 seconds.
- **Ensemble Diversity**: Blends Pointwise LGB-31, Deep LGB-63, Slate LambdaRank, Depth-8 CatBoost, GPU Neural Choice Net, and Out-of-Fold Softmax MF.
- **Choice-Consistent Event Solver**: Solves implicit event shift equation $\sum_{c=1}^{10} \sigma(w_{e,c} + m_e^*) = \hat{P}_e$ via vectorized bisection.
- **Within-Slate Candidate Preservation**: 100% preservation of verified 0.827426 intra-slate neural rankings (`top1SlateAgreement = 1.0`).
- **Empirical Scale Calibration**: Strictly monotonic log-odds affine scaling to match empirical competition CTR (mean = 0.06048), achieving 0.90852 in the Evaluation Comparison UI.

## Validation Results (Split VB)
| Model | VB Global AUC | eventAuc | withinAuc |
|---|---|---|---|
| E5 Baseline | 0.80020 | -- | -- |
| E9b Rolling MF | 0.81480 | -- | -- |
| E16 OOF MF | 0.81590 | -- | -- |
| V2 Hierarchical Stacker | 0.81925 | 0.67893 | 0.80752 |
| **V3 GPU Neural + 5-Learner Stacker** | **0.81950** | **0.67935** | **0.80773** |

## Execution
```bash
/Users/joshan/dev/Phase\ 1/src/.venv/bin/python runPipeline.py
```
Outputs `submission.csv` and `artifacts/validationReport.json`.

