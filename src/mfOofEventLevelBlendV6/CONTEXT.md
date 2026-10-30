# Context: mfOofEventLevelBlendV6

## Module Purpose
Self-contained module implementing V6 of the multi-family out-of-fold event-level blending pipeline, featuring enhanced point-in-time features (`pointInTimeFeaturesV6.py`), position bias handling, multi-horizon exponential repeat decay, intra-slate softmax competition, and an optimized event-to-within variance ratio (`0.2735`).

## File Map
- `pointInTimeFeaturesV6.py`: Dedicated feature engineering module containing position index, multi-scale decay (1h, 6h, 24h, 72h, 168h), immediate repeat indicator, non-linear cross terms, and intra-slate softmax competition shares.
- `blendEventAndWithinLevel.py`: Bi-level synthesis anchoring on 0.827468 champion with 0.2735 variance ratio and monotonic probability calibration.
- `hierarchicalStackerController.py`: 7-learner committee (GPU Slate Transformer, Pointwise LightGBM-31, Deep LightGBM-63, CatBoost-8, Slate Pairwise LambdaRank, Softmax MF, Dual-Family Propensity).
- `collaborativeFilteringService.py`: SVD user fold-in, refined choice factors, and bipartite graph propagation.
- `outOfFoldMfService.py`: Multi-view out-of-fold collaborative filtering and graph propagation.
- `eventPropensityModel.py`: Event-level click propensity modeling.
- `gpuSlateChoiceModel.py`: Apple Silicon MPS dual-layer transformer and propensity networks.
- `validationService.py`: Split creation and validation metrics.
- `commonConfig.py`: Paths, timer utilities, dataset reconstruction from arrays.npz.
- `runPipeline.py`: Main orchestration script.
- `submission.csv`: Generated final submission (529,390 rows, mean 0.06048, 0 nulls).

## Verification
- Rows: 529,390
- Target Mean: 0.06048
- Null count: 0
- Bounds: [3.51e-6, 0.999825]
- Top-1 flips vs 0.827468 champion: 163 (0.3079%)

