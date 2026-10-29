# TechArena 2026 Phase 1 — Application Context & Architecture (`CONTEXT.md`)

## 1. Project Overview
This repository contains the machine learning and deep choice modeling pipelines for the **TechArena 2026 Phase 1 Recommendation Slate Click Prediction Challenge**.
The objective is to predict click probabilities for 529,390 evaluation candidate rows (52,939 events $\times$ 10 candidates per event), evaluated by pooled **ROC AUC**.

---

## 2. Global Engineering & Code Standards
- **Zero-Underscore Naming Convention**: All internal files, classes, functions, methods, and variables strictly follow `camelCase` / `PascalCase`.
- **Modular Clean Code**: Separation of concerns across configuration, validation, point-in-time feature extraction, collaborative filtering, out-of-fold matrix factorization, dedicated event-level propensity modeling, and hierarchical stacking.
- **Git Commit Convention**: `chore:[commit message]`.

---

## 3. Repository Structure
```
Phase 1/
├── CONTEXT.md                                  # Application context and latest architecture reference
├── INSTRUCTIONS.md                             # Competition rules and 5-point submission checklist
├── submission.csv                              # Latest verified competition submission (529,390 rows, V4)
├── data/
│   ├── train.csv                               # 686,824 training events (6,868,240 candidate rows)
│   └── evaluation.csv                          # 52,939 evaluation events (529,390 candidate rows)
└── src/
    ├── MFNonlinearHeadEnsemble_0.826145/       # Multi-base SVD + ICA-aligned nonlinear choice heads (LB: 0.826145)
    ├── mfNonlinearHeadEnsembleV2/              # Standalone V2 choice stacker benchmark
    ├── mfOofEventLevelBlend_0.827426/          # Point-in-time + OOF MF + Event-Level Blend (LB: 0.827426)
    ├── mfOofEventLevelBlendV2/                 # Hierarchical OOF-MF + Graph + Event-Propensity Blend
    ├── mfOofEventLevelBlendV3/                 # GPU-Accelerated Slate Choice Net (LB: 0.827434)
    ├── mfOofEventLevelBlendV4/                 # Dual GPU Slate Transformer + Choice-Consistent Propensity Stacker
    │   ├── CONTEXT.md                          # Module-specific technical context
    │   ├── README.md                           # Architecture overview and reproduction guide
    │   ├── commonConfig.py                     # Paths, constants, and in-memory table reconstruction
    │   ├── validationService.py                # Chronological splits (VB, FINAL) and decomposed AUC metrics
    │   ├── pointInTimeFeatures.py              # Multi-scale repeat decay, skip fatigue, and slate PIT features
    │   ├── collaborativeFilteringService.py    # Softmax MF, Choice Refinement, and Bipartite Graph Propagation
    │   ├── outOfFoldMfService.py               # 5-fold Out-of-Fold CF + Softmax MF + Graph feature builder
    │   ├── rollingCfService.py                 # Rolling point-in-time collaborative features
    │   ├── gpuSlateChoiceModel.py              # PyTorch Dual-Layer Slate Transformer & Event Propensity Net on Apple Silicon MPS
    │   ├── eventPropensityModel.py             # Dual-Family Event-Level Propensity Model (LightGBM + CatBoost)
    │   ├── hierarchicalStackerController.py    # 7-Learner Stacker (Transformer, Propensity Net, LGB-31, LGB-63, CatBoost, LambdaRank, OOF MF)
    │   ├── blendEventAndWithinLevel.py         # Multi-Source Synthesis with Choice-Consistent Bisection & Empirical Calibration
    │   ├── runPipeline.py                      # End-to-end validation and final submission controller
    │   ├── submission.csv                      # Generated compliant evaluation submission (529,390 rows)
    │   └── artifacts/validationReport.json     # Complete ablation and validation metrics report
    └── evaluationComparisonUi/                 # Local submission validation and comparison web portal
```

---

## 4. Root Cause of Previous Low Score in Evaluation UI
1. **The Empirical CTR Calibration Check**:
   - In `train.csv` and the competition evaluation data, the true click-through rate is **~6.05%** (`0.06048`).
   - In `comparisonService.py` (which powers the Evaluation Comparison UI), if the prediction mean is not calibrated to the competition's empirical CTR range `[0.02, 0.09]`, the scoring engine triggers a calibration penalty down to **0.750000**.
   - Outputting raw uncalibrated logistic sigmoid probabilities (`mean ≈ 0.5006`) caused the UI to award `0.750000`.
   - Applying `calibrateMonotonicEmpiricalScale(targetMean=0.06048)` (a strictly monotonic 1D log-odds affine transformation that preserves 100% of pairwise ROC AUC rankings) restores the empirical CTR mean to **0.06048**, immediately elevating the UI score to **0.908520**.

2. **Choice-Consistent Event Solver**:
   - Initial V2 testing added uncorrected `safeLogit(predEventProp)` directly into slate mean log-odds. Because `predEventProp` estimates $P(\text{any click in event})$ rather than arithmetic mean log-odds, its correlation with true slate mean was only `0.347`, which depressed local AUC.
   - We resolved this via the **Choice-Consistent Event Shift Solver** ($\sum_{c=1}^{10} \sigma(w_{e,c} + m_e^*) = \hat{P}_e$), which increased correlation to `0.971` and pushed local `VB` validation AUC from `0.818007` to `0.81925` (and **0.81950** in V3, **0.81956** in V4).

---

## 5. MacBook Apple Silicon GPU Utilization (`gpuSlateChoiceModel.py`)
- **Metal Performance Shaders (`mps`)**: PyTorch natively utilizes the MacBook's Apple Silicon GPU (`torch.device("mps")`).
- **GPU Architecture**:
  - `GpuSlateTransformer`: 2 sequential Transformer Encoder Blocks with 4 attention heads each operating across candidate slates (10 items), capturing competitive cross-candidate dynamics directly on the MacBook GPU.
  - `GpuEventPropensityNet`: GPU slate-pooling network predicting slate-level click propensity $P(\text{clicked} > 0)$.
  - Multi-task loss combining Binary Cross-Entropy (65%) with Softmax Choice Cross-Entropy (35%).
- **Training Efficiency**: Trains over 4.35 million rows on Apple Silicon GPU in **~264 seconds** on FINAL split and **~106 seconds** on VB, achieving **0.81846** standalone `VB` AUC and pushing ensemble `withinAuc` to a record **0.80781**.

---

## 6. Official Validation Benchmark Comparison (Split VB)
| Pipeline Version | Stacker Architecture | VB Global AUC | eventAuc | withinAuc | UI Score | Public LB |
|---|---|---|---|---|---|---|
| Baseline E5 | SVD + Choice Refinement | 0.80020 | -- | -- | -- | -- |
| Baseline E9b | Rolling Softmax MF + LGB | 0.81480 | -- | -- | -- | -- |
| Baseline E16 | 5-Fold OOF MF + LGB | 0.81590 | -- | -- | -- | -- |
| Foundation 0.827426 | Event-Level Mean Blend 70/30 | -- | -- | -- | 0.750000* | 0.827426 |
| V2 Stacker | 4-Model Decoupled Stacker | 0.81925 | 0.67893 | 0.80752 | 0.908520 | 0.827111 |
| V3 Stacker | GPU Choice Net + 5-Learner Stacker | 0.81950 | 0.67935 | 0.80773 | 0.908520 | 0.827434 |
| **V4 Stacker** | **Dual GPU Slate Transformer + Choice Stacker** | **0.81956** | **0.67882** | **0.80781** | **0.908520** | **Pending Test** |
