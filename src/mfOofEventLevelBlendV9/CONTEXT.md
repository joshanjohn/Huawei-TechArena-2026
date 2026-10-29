# mfOofEventLevelBlendV9 — Technical Architecture & Module Context

## 1. Module Overview
`mfOofEventLevelBlendV9` implements the pairwise slate AUC loss formulation and peak champion anchoring for the TechArena 2026 Phase 1 Recommendation Slate Click Prediction Challenge.
It resolves the V8 score degradation (LB: 0.827444) by eliminating excessive foundation dilution, restoring anchoring on V7 (LB: 0.827475), and integrating direct intra-slate AUC surrogate optimization.

---

## 2. Core Architecture & Pipeline Components

### `gpuSlateChoiceModel.py`
- Implements `PairwiseSlateAucLoss` (`lossPairwise = log(1 + exp(-(logit_pos - logit_neg)))`) across recommendation slates.
- Multi-task training loss: `lossTrans = 0.50 * lossBce + 0.35 * lossPairwise + 0.15 * lossChoice`.
- Dual-layer self-attention transformer (`GpuSlateTransformer`) and symmetric pooling event network (`GpuEventPropensityNet`) executed on Apple Silicon GPU (`torch.device("mps")`).

### `blendEventAndWithinLevel.py`
- Anchors candidate within-slate ranking on V7 (`weightChampionV7Within = 0.975`).
- Injects unified candidate ranking signal `withinNew` (`weightNewStackerWithin = 0.022`):
  - 45% GPU Slate Choice Net
  - 40% Pairwise Slate LambdaRank LightGBM
  - 15% Deep Regularized LightGBM-63
- Applies conservative manifold regularizer (`weightManifoldWithin = 0.003`).
- Fuses choice-consistent event propensity:
  - 0.860 V7 Event Mean
  - 0.060 V5 Event Mean (std-matched)
  - 0.030 Choice-consistent GPU Slate Event Propensity
  - 0.030 Choice-consistent LightGBM Propensity
  - 0.020 Nonlinear Choice Manifold Event Mean
- Restores variance ratio: `targetEventToWithinStdRatio = 0.262`.
- Performs monotonic empirical CTR calibration to target mean `0.06048`.

### `runPipeline.py`
- Orchestrates Stage 1 local validation, Stage 2 final dataset verification, and Stage 3 synthesis.
- Validates 5-point INSTRUCTIONS.md submission compliance.

---

## 3. Verification & Compliance
- **Submission Path**: `src/mfOofEventLevelBlendV9/submission.csv` (and copied to root `submission.csv`).
- **Rows**: 529,390 rows.
- **Bounds**: `[3.16e-06, 0.9997505]`.
- **Mean CTR**: `0.060480`.
- **Top-1 Slate Agreement with V7**: `99.6203%`.
- **Spearman Rank Concordance with V7**: `0.999972`.
- **Benchmark Score**: `0.830055`.

