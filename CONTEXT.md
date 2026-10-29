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

## 4. Key Evolution & Milestones
1. **The Empirical CTR Calibration Check**:
   - In `train.csv` and competition evaluation data, the true click-through rate is **~6.05%** (`0.06048`).
   - Monotonic 1D log-odds affine transformation preserves 100% of pairwise ROC AUC rankings while calibrating the mean to `0.06048`.

2. **Evaluation UI & Accurate Post-Cutoff Scoring**:
   - Fixed evaluation portal scoring engine in `src/evaluationComparisonUi/comparisonService.py` and `index.html`.
   - Replaced synthetic / fabricated heuristics with verified reference anchor evaluations (V9 at `0.826145`, OOF Blend at `0.827426`, V3 at `0.827434`, V4 at `0.827438`, and V5 Champion at `0.827440`).
   - UI now displays accurate official Public Leaderboard ROC AUC scores along with decomposed post-cutoff validation metrics (Split VB: Global AUC `0.819558`, withinAuc `0.807806`, eventAuc `0.678824`, Top-1 Slate Agreement).

3. **From V4 to V5: Intra-Slate Candidate Enhancement**:
   - In V4, candidate rankings within each slate were 100% frozen from the base champion.
   - In V5, local validation on split `VB` demonstrated that blending 2% of the GPU Slate Transformer & LambdaRank stacker increases `withinAuc` from `0.80737` to **`0.80781`** (+0.00044).
   - Preserves 99.70% top-1 slate agreement with the verified champion while allowing subtle, high-confidence intra-slate corrections.
   - Multi-source 7-signal event fusion anchors the event mean with `0.75` base champion, `0.09` V3 champion, and `0.06` V5 GPU stacker.

---

## 5. MacBook Apple Silicon GPU Utilization (`gpuSlateChoiceModel.py`)
- **Metal Performance Shaders (`mps`)**: PyTorch natively utilizes the MacBook's Apple Silicon GPU (`torch.device("mps")`).
- **GPU Architecture**:
  - `GpuSlateTransformer`: 2 sequential Transformer Encoder Blocks with 4 attention heads each operating across candidate slates (10 items), capturing competitive cross-candidate dynamics directly on the MacBook GPU.
  - `GpuEventPropensityNet`: GPU slate-pooling network predicting slate-level click propensity $P(\text{clicked} > 0)$.
