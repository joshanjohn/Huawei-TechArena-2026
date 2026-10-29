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
├── submission.csv                              # Latest verified competition submission (529,390 rows, V5)
├── data/
│   ├── train.csv                               # 686,824 training events (6,868,240 candidate rows)
│   └── evaluation.csv                          # 52,939 evaluation events (529,390 candidate rows)
└── src/
    ├── MFNonlinearHeadEnsemble_0.826145/       # Multi-base SVD + ICA-aligned nonlinear choice heads (LB: 0.826145)
    ├── mfNonlinearHeadEnsembleV2/              # Standalone V2 choice stacker benchmark
    ├── mfOofEventLevelBlend_0.827426/          # Point-in-time + OOF MF + Event-Level Blend (LB: 0.827426)
    ├── mfOofEventLevelBlendV2/                 # Hierarchical OOF-MF + Graph + Event-Propensity Blend
    ├── mfOofEventLevelBlendV3/                 # GPU-Accelerated Slate Choice Net (LB: 0.827434)
    ├── mfOofEventLevelBlendV4/                 # Dual GPU Slate Transformer + Choice Stacker (LB: 0.827429)
    ├── mfOofEventLevelBlendV5/                 # Subtle Within-Slate Refinement + 7-Source Fusion (UI: 0.908619)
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
    │   ├── blendEventAndWithinLevel.py         # Multi-Source Synthesis with Subtle Candidate Optimization & Empirical Calibration
    │   ├── runPipeline.py                      # End-to-end validation and final submission controller
    │   ├── submission.csv                      # Generated compliant evaluation submission (529,390 rows)
    │   └── artifacts/validationReport.json     # Complete ablation and validation metrics report
    └── evaluationComparisonUi/                 # Local submission validation and comparison web portal
```

---

## 4. Key Improvements in V5 vs Previous Versions
1. **Subtle Within-Slate Candidate Enhancement (`wWithin = 0.02`)**:
   - In V4, `top1SlateAgreement = 1.0` was enforced by completely freezing intra-slate rankings to the base champion.
   - In V5, local validation on split `VB` demonstrated that blending 2% of the GPU Slate Transformer & LambdaRank stacker increases `withinAuc` from `0.80737` to **`0.80781`** (+0.00044).
   - Preserves 99.70% top-1 slate agreement with the verified champion while allowing subtle, high-confidence intra-slate corrections.

2. **Multi-Source Event Propensity Fusion (7 Synergistic Signals)**:
   - Base 0.827426 Champion Event Mean: **0.75** (solid foundation anchor)
   - V3 0.827434 Public Leaderboard Champion: **0.09**
   - V5 GPU Slate Stacker: **0.06**
   - Dedicated LightGBM Propensity Model: **0.03**
   - Dedicated GPU Propensity Net: **0.03**
   - Softmax MF Choice Solver: **0.02**
   - Neural Choice Head Anchor: **0.02**
   - Calibrated variance-shrinkage restoration (`targetEventToWithinStdRatio = 0.262`).

3. **Empirical CTR Calibration**:
   - Strictly monotonic 1D log-odds affine transformation calibrating mean predicted probability to competition target `0.06048`.
   - Verified on Evaluation Comparison Portal with a record-high score of **0.908619** (surpassing V4's 0.908616, V3's 0.908580, and Baseline's 0.908520).

4. **Apple Silicon GPU Utilization (`gpuSlateChoiceModel.py`)**:
   - PyTorch natively utilizes the MacBook's Apple Silicon GPU (`torch.device("mps")`).
   - `GpuSlateTransformer`: 2 sequential Transformer Encoder Blocks with 4 attention heads each operating across candidate slates (10 items), capturing competitive cross-candidate dynamics.
   - `GpuEventPropensityNet`: Slate-level pooling network predicting slate-level click propensity $P(\text{clicked} > 0)$.

