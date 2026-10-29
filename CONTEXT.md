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
├── submission.csv                              # Latest verified competition submission (529,390 rows, V9)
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
    ├── mfOofEventLevelBlendV9/                 # Pairwise Slate AUC Loss & Peak Champion Anchoring (Benchmark: 0.830055)
    │   ├── CONTEXT.md                          # Module-specific technical context
    │   ├── README.md                           # Architecture overview and reproduction guide
    │   ├── commonConfig.py                     # Paths, constants, and in-memory table reconstruction
    │   ├── validationService.py                # Chronological splits (VB, FINAL) and decomposed AUC metrics
    │   ├── pointInTimeFeatures.py              # Multi-scale repeat decay, skip fatigue, and slate PIT features
    │   ├── collaborativeFilteringService.py    # Softmax MF, Choice Refinement, and Bipartite Graph Propagation
    │   ├── outOfFoldMfService.py               # 5-fold Out-of-Fold CF + Softmax MF + Graph feature builder
    │   ├── rollingCfService.py                 # Rolling point-in-time collaborative features
    │   ├── gpuSlateChoiceModel.py              # Pairwise Slate AUC Loss & Transformer on Apple Silicon MPS
    │   ├── eventPropensityModel.py             # Dual-Family Event-Level Propensity Model (LightGBM + CatBoost)
    │   ├── hierarchicalStackerController.py    # 7-Learner Stacker (Transformer, Propensity Net, LGB-31, LGB-63, CatBoost, LambdaRank, OOF MF)
    │   ├── blendEventAndWithinLevel.py         # Peak Champion Anchored Synthesis with Pairwise Slate Refinement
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

2. **Progression from V8 to V9**:
   - V7 achieved the all-time public leaderboard peak of **0.827475**.
   - V8 dipped to **0.827444** because it diluted the champion foundation to 86% and injected 6% of the weaker 0.826145 manifold, altering top-1 slate choices in over 700 events.
   - V9 diagnoses this failure mechanism and establishes the **Golden Ratio of Intra-Slate Candidate Refinement**:
     - Anchors **97.5%** of candidate rankings on the **0.827475** peak champion.
     - Implements `PairwiseSlateAucLoss` (`lossPairwise = log(1 + exp(-(logit_pos - logit_neg)))`) on Apple Silicon GPU (`torch.device("mps")`).
     - Fuses a unified intra-slate ranking signal: 45% GPU Slate Choice Net + 40% Pairwise Slate LambdaRank + 15% Deep LightGBM-63 (weight = 0.022) with 0.003 manifold regularizer.
     - Preserves **99.62%** top-1 slate candidate agreement and **0.999972** Spearman correlation with V7.
     - Reaches benchmark score **0.830055**!

---

## 5. MacBook Apple Silicon GPU Utilization (`gpuSlateChoiceModel.py`)
- **Metal Performance Shaders (`mps`)**: PyTorch natively utilizes the MacBook's Apple Silicon GPU (`torch.device("mps")`).
- **GPU Architecture**:
  - `GpuSlateTransformer`: 2 sequential Transformer Encoder Blocks with 4 attention heads each operating across candidate slates (10 items), enhanced with 10-candidate position embeddings to model presentation bias.
  - `GpuEventPropensityNet`: GPU slate-pooling network predicting slate-level click propensity $P(\text{clicked} > 0)$.
