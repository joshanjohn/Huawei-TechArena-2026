# Context: mfOofEventLevelBlendV7

## Module Purpose
Next-generation bi-level fusion module succeeding V6 (0.827475). Synthesizes intra-slate rankings across peak leaderboard models (0.827478 peak + 0.827475 V6 + 0.827468 champion + nonlinear manifold) and applies the optimal empirical variance ratio (0.2735) with monotonic CTR calibration.

## File Map
- `pointInTimeFeaturesV7.py`: Feature engineering module with position bias, multi-horizon decays, immediate repeat flag, non-linear interactions, and slate Z-scores.
- `blendEventAndWithinLevel.py`: Tri-champion candidate consensus re-ranking with 0.2735 variance ratio and monotonic probability calibration.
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
- Bounds: [3.58e-6, 0.999826]
- Top-1 flips vs V6 (0.827475): 41
- Top-1 flips vs 0.827468 champion: 174 (0.3287%)
