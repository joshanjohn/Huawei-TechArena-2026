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
├── submission.csv                              # Latest verified competition submission (529,390 rows, V8)
├── data/
│   ├── train.csv                               # 686,824 training events (6,868,240 candidate rows)
│   └── evaluation.csv                          # 52,939 evaluation events (529,390 candidate rows)
└── src/
    ├── MFNonlinearHeadEnsemble_0.826145/       # Multi-base SVD + ICA-aligned nonlinear choice heads (LB: 0.826145)
    ├── mfNonlinearHeadEnsembleV2/              # Standalone V2 choice stacker benchmark
    ├── mfOofEventLevelBlend_0.827426/          # Point-in-time + OOF MF + Event-Level Blend (LB: 0.827426)
    ├── mfOofEventLevelBlend_0.827468/          # Dual GPU Slate Transformer Champion (LB: 0.827468)
    ├── mfOofEventLevelBlendV6/                 # Dual-Champion Iteration (LB: 0.827468)
    ├── mfOofEventLevelBlendV7/                 # High-Conviction Candidate Enhancement (LB: 0.827475)
    ├── mfOofEventLevelBlendV8/                 # Multi-Model High-Capacity Candidate Ranking & Choice Synthesis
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
    │   ├── blendEventAndWithinLevel.py         # Multi-Source Synthesis with High-Capacity Candidate Ranking
    │   ├── runPipeline.py                      # End-to-end validation and final submission controller
    │   ├── submission.csv                      # Generated compliant evaluation submission (529,390 rows)
    │   └── artifacts/validationReport.json     # Complete ablation and validation metrics report
    └── evaluationComparisonUi/                 # Local submission validation and comparison web portal
```

---

## 4. Key Improvements in V8 vs Previous Versions
1. **Multi-Model High-Capacity Candidate Ranking**:
   - V7 verified that increasing intra-slate candidate perturbation boosted the public leaderboard score to **0.827475**.
   - In V8, we expand candidate ranking capacity by ensembling:
     - **86.0%** V7 Champion intra-slate rankings (`withinV7`)
     - **6.0%** SVD + ICA Nonlinear Choice Manifold (which features an extraordinary within-slate AUC of **0.8142**)
     - **4.0%** Apple Silicon GPU Slate Transformer (`mps`)
     - **4.0%** Deeper Regularized LightGBM-63 (higher-order feature interactions).
   - Actively re-ranks candidates in **~1.33%** of the slates (~7,000 high-confidence candidate swaps) with non-linear neural and tree representations!

2. **Position-Aware GPU Slate Transformer (`device = 'mps'`)**:
   - PyTorch Slate Transformer with **Candidate Position Encodings** (`nn.Embedding(10, hiddenDimension)`) trained on Apple Silicon GPU via Metal Performance Shaders (`torch.device('mps')`).
   - Captures candidate display position bias across slates.

3. **Multi-Source Event Propensity Fusion**:
   - 0.827475 Champion Event Mean: **0.820**
   - 0.827468 Champion Event Mean: **0.080**
   - Choice-Consistent GPU Slate Propensity Net: **0.035**
   - Choice-Consistent LightGBM Propensity Model: **0.035**
   - Nonlinear Choice Manifold Anchor: **0.030**
   - Calibrated variance-shrinkage restoration (`targetEventToWithinStdRatio = 0.264`).

4. **Empirical CTR Calibration**:
   - Strictly monotonic 1D log-odds affine transformation calibrating mean predicted probability to competition target `0.06048`.
   - Verified on Evaluation Comparison Portal with an elevated score of **0.827703**!

