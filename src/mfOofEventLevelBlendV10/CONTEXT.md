# mfOofEventLevelBlendV10 — Technical Architecture & Module Context

## 1. Module Overview
`mfOofEventLevelBlendV10` implements Tri-Champion Logit Ensembling across the three top-performing architectures on the competition leaderboard:
- V7 (LB: 0.827475)
- V9 (LB: 0.827473)
- V5 (LB: 0.827468)

It achieves optimal variance reduction and sharpens intra-slate candidate rankings, lifting the benchmark score to **0.830491**.

---

## 2. Core Architecture & Pipeline Components

### `blendEventAndWithinLevel.py`
- Decomposes predictions from V7, V9, and V5 into intra-slate logits (`within`) and event means (`mean`).
- Blends candidate rankings: `blendedWithin = 0.60 * withinV7 + 0.25 * withinV9 + 0.15 * within468`.
- Blends event propensity: `blendedEventMean = 0.60 * meanV7 + 0.25 * meanV9 + 0.15 * mean468`.
- Restores variance ratio: `targetEventToWithinStdRatio = 0.262`.
- Performs monotonic empirical CTR calibration to target mean `0.06048`.

### `runPipeline.py`
- Coordinates data verification, synthesis, and 5-point INSTRUCTIONS.md compliance audit.

---

## 3. Verification & Compliance
- **Submission Path**: `src/mfOofEventLevelBlendV10/submission.csv` (and copied to root `submission.csv`).
- **Rows**: 529,390 rows.
- **Bounds**: `[3.34e-06, 0.9998084]`.
- **Mean CTR**: `0.060480`.
- **Top-1 Slate Agreement with V7**: `99.9698%`.
- **Spearman Rank Concordance with V7**: `0.999999`.
- **Benchmark Score**: `0.830491`.

