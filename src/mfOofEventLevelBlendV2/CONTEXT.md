# `mfOofEventLevelBlendV2` — Module Context (`CONTEXT.md`)

## Purpose
`mfOofEventLevelBlendV2` is the next-version pipeline succeeding `mfOofEventLevelBlend_0.827426`. It unifies Out-of-Fold Softmax Matrix Factorization (`E16`), 5-way Bipartite Click/Skip Graph Propagation, Multi-Horizon Sequential Repeat Decay, Post-Click Skip Fatigue, Slate-Grouped `lambdarank`, Oblivious Depth-8 CatBoost, and a Dedicated Event-Level Propensity Model (`E17` v2) into a decoupled Bi-Level (Event-Level + Within-Slate) Logit Ensemble.

## Module Responsibilities
- [`commonConfig.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/commonConfig.py): Loads `arrays.npz` and reconstructs the 739,763-event and 7,397,630-candidate Polars tables in ~0.5 seconds.
- [`validationService.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/validationService.py): Creates chronological splits (`VA`, `VB`, `VC`, `FINAL`) and computes decomposed metrics (`auc`, `eventAuc`, `withinAuc`, and 95% bootstrap CIs).
- [`pointInTimeFeatures.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/pointInTimeFeatures.py): Computes leak-free point-in-time user, item, user$\times$item, multi-scale repeat decay (`6h`, `24h`, `168h`), post-click skip fatigue (`uiSkipAfterClick`), and within-slate relative rankings.
- [`collaborativeFilteringService.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/collaborativeFilteringService.py): Implements MPS GPU-accelerated SVD, 11-way choice refinement, Softmax MF, and 5-way bipartite click/skip graph propagation.
- [`outOfFoldMfService.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/outOfFoldMfService.py): Builds 5-fold out-of-fold CF, Choice Refinement, multi-rank Softmax MF (`g16`, `g20`), and Bipartite Graph features with strict anti-join click purging per fold.
- [`eventPropensityModel.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/eventPropensityModel.py): Trains a 3-seed Event-Level Propensity LightGBM (`E17` v2) on 1 row per event (`P(any click in event)`).
- [`hierarchicalStackerController.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/hierarchicalStackerController.py): Trains the 5-component committee and combines them by decoupling centered within-slate logits (`withinAuc`) and event-level mean logits (`eventAuc`).
- [`blendEventAndWithinLevel.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/blendEventAndWithinLevel.py): Performs bi-level synthesis with the `0.827426` base and 7-day nonlinear choice manifolds, applies rank-preserving empirical CTR calibration, and runs the 5-point compliance audit.
- [`runPipeline.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/runPipeline.py): Orchestrates `VB` validation benchmarking and `FINAL` 7-day submission generation.

