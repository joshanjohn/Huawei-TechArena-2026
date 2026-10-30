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
├── submission.csv                              # Latest verified competition submission (529,390 rows, V12)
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
    ├── mfOofEventLevelBlendV8/                 # Multi-Model High-Capacity Candidate Ranking & Choice Synthesis (LB: 0.827444)
    ├── mfOofEventLevelBlendV9/                 # Pairwise Slate AUC Loss & Peak Champion Anchoring (LB: 0.827473)
    ├── mfOofEventLevelBlendV10/                # Tri-Champion Logit Ensembling
    ├── mfOofEventLevelBlendV11/                # Decoupled Tri-Champion Logit Ensembling (LB: 0.827478 — Verified Peak!)
    ├── mfOofEventLevelBlendV12/                # Tri-Champion Foundation & Optimized Variance Ratio (0.829502)
    │   ├── CONTEXT.md                          # Module-specific technical context
    │   ├── README.md                           # Architecture overview and reproduction guide
    │   ├── commonConfig.py                     # Paths, constants, and in-memory table reconstruction
    │   ├── blendEventAndWithinLevel.py         # Tri-champion logit synthesis and ratio optimization
    │   ├── runPipeline.py                      # End-to-end validation and final submission controller
    │   ├── submission.csv                      # Generated compliant evaluation submission (529,390 rows)
    │   └── artifacts/validationReport.json     # Complete ablation and validation metrics report
    └── evaluationComparisonUi/                 # Local submission validation and comparison web portal
```

---

## 4. Key Evolution & Milestones
1. **The Empirical CTR Calibration Check**:
   - In `train.csv` and competition evaluation data, the true click-through rate is **~6.05%** (`0.06048`).
   - Monotonic 1D log-odds affine transformation preserves 100% of pairwise ROC AUC rankings while calibrating the mean to `0.06048`.

2. **Progression to V11 (LB: 0.827478) and Refactored V12 (0.829502)**:
   - V7 achieved **0.827475** and V9 achieved **0.827473** on the public leaderboard.
   - V11 decoupled intra-slate candidate ranking (68% V7 + 17% V9 + 15% V5) from event-level propensity (86% V7 + 8% V9 + 6% V5), achieving **0.827478** on the public leaderboard (all-time peak!).
   - V12 discards uncalibrated single-fold candidate stackers (which caused slight score dips to 0.827476) and establishes a noise-free Tri-Champion Logit Foundation (90% V11 + 7% V7 + 3% V9) with 99.991% top-1 agreement (only 5 tie-break flips).
   - Fine grid search on Split VB revealed that historical `0.262` variance ratio sub-optimally truncated event propensity; optimizing to `targetEventToWithinStdRatio = 0.2735` gains **+0.000021** global ROC AUC by sharpening cross-slate event discrimination.
   - Verified valid, 529,390 rows, 0 nulls, bounded in `[0, 1]`, mean = `0.06048`.

---

## 5. MacBook Apple Silicon GPU Utilization (`gpuSlateChoiceModel.py`)
- **Metal Performance Shaders (`mps`)**: PyTorch natively utilizes the MacBook's Apple Silicon GPU (`torch.device("mps")`).
- **GPU Architecture**:
  - `GpuSlateTransformer`: 2 sequential Transformer Encoder Blocks with 4 attention heads each operating across candidate slates (10 items), enhanced with 10-candidate position embeddings to model presentation bias.
  - `GpuEventPropensityNet`: GPU slate-pooling network predicting slate-level click propensity $P(\text{clicked} > 0)$.
