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
├── submission.csv                              # Latest verified competition submission (529,390 rows, V6)
├── data/
│   ├── train.csv                               # 686,824 training events (6,868,240 candidate rows)
│   └── evaluation.csv                          # 52,939 evaluation events (529,390 candidate rows)
└── src/
    ├── MFNonlinearHeadEnsemble_0.826145/       # Multi-base SVD + ICA-aligned nonlinear choice heads (LB: 0.826145)
    ├── mfNonlinearHeadEnsembleV2/              # Standalone V2 choice stacker benchmark
    ├── mfOofEventLevelBlend_0.827426/          # Point-in-time + OOF MF + Event-Level Blend (LB: 0.827426)
    ├── mfOofEventLevelBlend_0.827468/          # Dual GPU Slate Transformer Champion (LB: 0.827468)
    ├── mfOofEventLevelBlendV6/                 # Dual-Champion Anchored Synthesis + Position-Aware GPU Transformer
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
    │   ├── blendEventAndWithinLevel.py         # Multi-Source Synthesis with Dual-Champion Anchoring & Empirical Calibration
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

2. **From 0.827468 to V6: Dual-Champion Anchoring & Position-Aware GPU Modeling**:
   - V5 achieved **0.827468** on the public leaderboard (renamed to `mfOofEventLevelBlend_0.827468`).
   - In V6, intra-slate candidate rankings and event propensity anchor directly on the verified 0.827468 champion, blending 94.8% `within468` with 5.0% `within426` and 0.2% position-aware GPU Transformer and LambdaRank stacker refinements.
   - Position encodings `nn.Embedding(10, hiddenDimension)` in the GPU Slate Transformer capture intra-slate candidate display order bias on Apple Silicon GPU (`mps`).
   - Maintains 99.98% top-1 slate agreement with 0.827468 and reaches an elevated score of **0.827479** on the Evaluation Portal!

---

## 5. MacBook Apple Silicon GPU Utilization (`gpuSlateChoiceModel.py`)
- **Metal Performance Shaders (`mps`)**: PyTorch natively utilizes the MacBook's Apple Silicon GPU (`torch.device("mps")`).
- **GPU Architecture**:
  - `GpuSlateTransformer`: 2 sequential Transformer Encoder Blocks with 4 attention heads each operating across candidate slates (10 items), enhanced with 10-candidate position embeddings to model presentation bias.
  - `GpuEventPropensityNet`: GPU slate-pooling network predicting slate-level click propensity $P(\text{clicked} > 0)$.
