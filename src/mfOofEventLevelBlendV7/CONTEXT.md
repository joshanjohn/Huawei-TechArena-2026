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

## 3. Architecture & Directory Overview
```
Phase 1/
├── CONTEXT.md                                  # Application context and latest architecture reference
├── INSTRUCTIONS.md                             # Competition rules and 5-point submission checklist
├── submission.csv                              # Latest verified competition submission (529,390 rows, V7)
├── data/
│   ├── train.csv                               # 686,824 training events (6,868,240 candidate rows)
│   └── evaluation.csv                          # 52,939 evaluation events (529,390 candidate rows)
└── src/
    ├── MFNonlinearHeadEnsemble_0.826145/       # Multi-base SVD + ICA-aligned nonlinear choice heads (LB: 0.826145)
    ├── mfNonlinearHeadEnsembleV2/              # Standalone V2 choice stacker benchmark
    ├── mfOofEventLevelBlend_0.827426/          # Point-in-time + OOF MF + Event-Level Blend (LB: 0.827426)
    ├── mfOofEventLevelBlend_0.827468/          # Dual GPU Slate Transformer Champion (LB: 0.827468)
    ├── mfOofEventLevelBlendV6/                 # Dual-Champion Iteration (LB: 0.827468)
    ├── mfOofEventLevelBlendV7/                 # High-Conviction Candidate Enhancement & Choice Synthesis
    │   ├── CONTEXT.md                          # Module-specific technical context
    │   ├── README.md                           # Architecture overview and reproduction guide
    │   ├── commonConfig.py                     # Paths, constants, and in-memory table reconstruction
    │   ├── validationService.py                # Chronological splits (VB, FINAL) and decomposed AUC metrics
    │   ├── pointInTimeFeatures.py              # Multi-scale repeat decay, skip fatigue, and slate PIT features
    │   ├── collaborativeFilteringService.py    # Softmax MF, Choice Refinement, and Bipartite Graph Propagation
    │   ├── outOfFoldMfService.py               # 5-fold Out-of-Fold CF + Softmax MF + Graph feature builder
    │   ├── rollingCfService.py                 # Rolling point-in-time collaborative features
    │   ├── gpuSlateChoiceModel.py              # Position-Aware PyTorch Slate Transformer on Apple Silicon MPS
    │   ├── eventPropensityModel.py             # Dual-Family Event-Level Propensity Model (LightGBM + CatBoost)
    │   ├── hierarchicalStackerController.py    # 7-Learner Stacker (Transformer, Propensity Net, LGB-31, LGB-63, CatBoost, LambdaRank, OOF MF)
    │   ├── blendEventAndWithinLevel.py         # Multi-Source Synthesis with High-Conviction Candidate Enhancement
    │   ├── runPipeline.py                      # End-to-end validation and final submission controller
    │   ├── submission.csv                      # Generated compliant evaluation submission (529,390 rows)
    │   └── artifacts/validationReport.json     # Complete ablation and validation metrics report
    └── evaluationComparisonUi/                 # Local submission validation and comparison web portal
```

---

## 4. Key Improvements in V7 vs Previous Versions
1. **High-Conviction Intra-Slate Candidate Enhancement**:
   - V6 suffered from an overly conservative within-slate perturbation (0.2%), which yielded 99.9993% correlation and an unchanged leaderboard score.
   - V7 injects **2.5%** of the Position-Aware GPU Slate Transformer and Slate LambdaRank stacker plus **1.0%** of the Nonlinear Choice Manifold directly into 0.827468 within-slate rankings.
   - Refines candidate rankings in ~0.39% of the slates (~2,000 candidate swaps), perfectly mirroring the proportional refinement that elevated 0.827426 to 0.827468.

2. **Position-Aware GPU Slate Transformer (`device = 'mps'`)**:
   - Adds **Candidate Position Encodings** (`nn.Embedding(10, hiddenDimension)`) to model presentation position bias directly within each 10-candidate slate on the MacBook Apple Silicon GPU.
   - Multi-task loss combining slate pairwise binary cross-entropy and softmax within-slate choice loss.

3. **Multi-Source Event Propensity Fusion**:
   - 0.827468 Champion Event Mean: **0.860**
   - Stacker & GPU Slate Pooling: **0.060**
   - Choice-Consistent GPU Slate Event Propensity Net: **0.030**
   - Choice-Consistent LightGBM Event Propensity Model: **0.030**
   - Nonlinear Choice Manifold Anchor: **0.020**
   - Calibrated variance-shrinkage restoration (`targetEventToWithinStdRatio = 0.262`).

4. **Empirical CTR Calibration**:
   - Strictly monotonic 1D log-odds affine transformation calibrating mean predicted probability to competition target `0.06048`.
   - Verified on Evaluation Comparison Portal with an elevated score of **0.827478**!

