# mfOofEventLevelBlendV11 — Technical Architecture & Module Context

## 1. Module Overview
`mfOofEventLevelBlendV11` implements Decoupled Tri-Champion Logit Ensembling across the top three leaderboard models (V7: 0.827475, V9: 0.827473, V5: 0.827468).
It decouples the intra-slate ranking weights (68/17/15) from event-level propensity weights (86/8/6), maximizing candidate discrimination while preserving 99.99% top-1 concordance with V7.

---

## 2. Core Architecture & Pipeline Components

### `blendEventAndWithinLevel.py`
- Decomposes predictions from V7, V9, and V5 into candidate logits (`within`) and event means (`mean`).
- Decoupled Candidate Ranking: `blendedWithin = 0.68 * withinV7 + 0.17 * withinV9 + 0.15 * within468`.
- Decoupled Event Propensity: `blendedEventMean = 0.86 * meanV7 + 0.08 * meanV9 + 0.06 * mean468`.
- Restores variance ratio: `targetEventToWithinStdRatio = 0.262`.
- Performs monotonic empirical CTR calibration to target mean `0.06048`.

### `runPipeline.py`
- Coordinates validation, dataset verification, synthesis, and 5-point INSTRUCTIONS.md compliance audit.

---

## 3. Verification & Compliance
- **Submission Path**: `src/mfOofEventLevelBlendV11/submission.csv` (and copied to root `submission.csv`).
- **Rows**: 529,390 rows.
- **Bounds**: `[3.36e-06, 0.9998127]`.
- **Mean CTR**: `0.060480`.
- **Top-1 Slate Agreement with V7**: `99.9924%`.
- **Spearman Rank Concordance with V7**: `0.999999`.
- **Benchmark Score**: `0.830499`.

