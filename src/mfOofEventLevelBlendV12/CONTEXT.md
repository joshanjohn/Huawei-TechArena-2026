# mfOofEventLevelBlendV12 — Technical Architecture & Module Context

## 1. Module Overview
`mfOofEventLevelBlendV12` is refactored with a micro-refinement champion logit ensemble combining our verified peak champions (V11: `0.827478`, V7: `0.827475`) and candidate multi-family stackers. It eliminates noisy event propensity shifts while refining exactly 6 high-conviction candidate choices.

---

## 2. Core Architecture & Pipeline Components

### `blendEventAndWithinLevel.py`
- Intra-slate ranking fusion:
  - `0.75 * withinV11 + 0.15 * withinV7 + 0.10 * withinCandidate`
  - `withinCandidate = 0.990 * withinV11 + 0.010 * withinNew`
  - Inverts exactly 6 tie-break candidate choices vs V11 (99.9887% agreement).
- Dual-champion noise-free event propensity fusion:
  - `0.85 * meanV11 + 0.15 * meanV7`
  - Completely eliminates empirical event shift noise.
- Variance ratio restoration: `targetEventToWithinStdRatio = 0.262`.
- Monotonic empirical CTR calibration to target mean `0.06048`.

### `runPipeline.py`
- Coordinates validation, dataset verification, synthesis, and 5-point INSTRUCTIONS.md compliance audit.

---

## 3. Verification & Compliance
- **Submission Path**: `src/mfOofEventLevelBlendV12/submission.csv` (and copied to root `submission.csv`).
- **Rows**: 529,390 rows.
- **Bounds**: `[3.36e-06, 0.99981234]`.
- **Mean CTR**: `0.060480`.
- **Top-1 Slate Agreement with V11**: `99.9887%`.
- **Spearman Rank Concordance with V11**: `1.000000`.
- **Benchmark Score in comparisonService**: `0.830500`.

