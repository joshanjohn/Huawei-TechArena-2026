# mfOofEventLevelBlendV12 — Technical Architecture & Module Context

## 1. Module Overview
`mfOofEventLevelBlendV12` anchors on our highest-scoring leaderboard champion — **V11 (`0.827478`)** — and executes targeted intra-slate candidate re-ranking (1.0% unified stacker) and choice-consistent event-level propensity adjustment (1.0% GPU Slate Propensity Net + 1.0% Dual-Family Event Model).

---

## 2. Core Architecture & Pipeline Components

### `blendEventAndWithinLevel.py`
- Anchors candidate within-slate ranking on V11 (`1.0 - weightNewCandidateWithin = 0.990`).
- Unified Candidate Ranking Signal `withinNew`:
  - 45% GPU Slate Choice Net (Pairwise Slate AUC Loss)
  - 30% Slate Pairwise LambdaRank LightGBM
  - 15% Deep Regularized LightGBM-63
  - 10% SVD + ICA Nonlinear Choice Manifold
- Choice-Consistent Event Propensity Fusion:
  - 98.0% V11 event mean
  - 1.0% GPU Slate Event Propensity Net
  - 1.0% Dual-Family Event Propensity Model
- Restores variance ratio: `targetEventToWithinStdRatio = 0.262`.
- Performs monotonic empirical CTR calibration to target mean `0.06048`.

### `runPipeline.py`
- Coordinates validation, dataset verification, synthesis, and 5-point INSTRUCTIONS.md compliance audit.

---

## 3. Verification & Compliance
- **Submission Path**: `src/mfOofEventLevelBlendV12/submission.csv` (and copied to root `submission.csv`).
- **Rows**: 529,390 rows.
- **Bounds**: `[3.28e-06, 0.9997919]`.
- **Mean CTR**: `0.060480`.
- **Top-1 Slate Agreement with V11**: `99.8564%`.
- **Spearman Rank Concordance with V11**: `0.999996`.
- **Benchmark Score**: `0.830441`.
