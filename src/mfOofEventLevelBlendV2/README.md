# MF + Out-of-Fold Graph-Propagated Hierarchical Blend V2 (`mfOofEventLevelBlendV2`)

Next-generation evolution of `mfOofEventLevelBlend_0.827426` (which scored **0.827426** on the public leaderboard).

## Root-Cause Analysis of `mfOofEventLevelBlend_0.827426`

1. **Unexploited `E16` (Out-of-Fold MF) and `E17` (Dedicated Event Propensity Model) in Final Submission**
   - Although `oof.py` (`E16`) improved local validation `VB` from `0.8148` (`E9b`) to `0.8159`, and `event_model.py` (`E17`) was created to directly predict $P(\text{any click in event})$, the `0.827426` submission (`README.md`) blended `E14_final` (trained on `lgbm_e10.yaml` without `oof.py` or `E17`).
2. **Arithmetic Mean Logit vs. 11-Way Softmax Choice Hurdle**
   - `blend_eventlevel.py` only mixed the arithmetic mean of the 10 candidate logits $\frac{1}{10}\sum_{c=1}^{10} \text{logit}(p_{e,c})$. In a 1-of-10 choice slate with a no-click outside option, event click propensity is governed by both the mean logit, the choice hurdle $\text{logit}\left(\sum_{c=1}^{10} p_{e,c}\right) = \text{logsumexp}_c(s_{e,c}) - s_{e,0}$, and dedicated event-level aggregates (`max`, `std`, Shannon entropy).
3. **Static Within-Slate Ordering**
   - `blend_eventlevel.py` kept `base`'s within-slate logits (`base - mb`) 100% static without incorporating within-slate refinements from Out-of-Fold MF, bipartite graph propagation, or pairwise `lambdarank`.
4. **Missing Multi-Horizon Repeat Decay & Post-Click Skip Fatigue**
   - `features.py` used only raw repeat count (`uih_cnt`) and time since last click (`uih_since`), missing multi-scale exponential memory decay ($\tau \in \{6\text{h}, 24\text{h}, 168\text{h}\}$) and post-click negative-exposure skip fatigue (`uiSkipAfterClick`: when a user was shown an item *after* clicking it previously and ignored it).

---

## Key Architectural Upgrades in `mfOofEventLevelBlendV2`

- [`commonConfig.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/commonConfig.py): Fast vectorized reconstruction of encoded event and candidate tables from `arrays.npz` in `0.5s`.
- [`pointInTimeFeatures.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/pointInTimeFeatures.py):
  - Multi-horizon repeat recency decay (`uihDecay6h`, `uihDecay24h`, `uihDecay168h`) and first-occurrence span (`uihFirstSince`).
  - Post-click negative exposure fatigue (`uiSkipAfterClick`), smoothed user-item CTR (`uiCtr`), and pre-window popularity shift (`itemLogRatio`).
  - Intra-slate relative rankings (`Rank`, `GapMax`, `DiffMean`, `ZScore`, `EvMax`, `EvMean`, `EvStd`) for tabular item and repeat signals.
- [`collaborativeFilteringService.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/collaborativeFilteringService.py) & [`outOfFoldMfService.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/outOfFoldMfService.py):
  - MPS GPU-accelerated 5-fold Out-of-Fold multi-rank (`g16` + `g20`) 11-way Softmax Matrix Factorization and Choice-Likelihood SVD Refinement.
  - 5-way bipartite click/skip graph propagation (`mfPropClickers`, `mfPropUserHist`, `mfPropTwoHop`, and negative-exposure skip vector `mfPropNegSkip`).
  - Intra-slate runner-up margin (`mfMargin2nd`), choice hurdle (`mfLse`), and slate Shannon entropy (`mfSlateEntropy`).
- [`eventPropensityModel.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/eventPropensityModel.py):
  - Dedicated Event-Level Propensity LightGBM (`E17` v2) trained on 1 row per event (`P(any click in event)`) using slate `logsumexp`, probability sums, runner-up margins, entropy, and user activity features.
- [`hierarchicalStackerController.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/hierarchicalStackerController.py):
  - Decouples Within-Slate Ranking (`withinAuc`) and Event-Level Propensity (`eventAuc`):
    1. Multi-seed Pointwise Binary LightGBM
    2. Slate-Grouped Pairwise `lambdarank` LightGBM (injected strictly into centered within-slate logits)
    3. Oblivious Depth-8 CatBoost Classifier
    4. Out-of-Fold Softmax MF Direct Logit Anchor
    5. Dedicated Event-Level Propensity Model (injected strictly into event-level mean logits)
- [`blendEventAndWithinLevel.py`](file:///Users/joshan/dev/Phase%201/src/mfOofEventLevelBlendV2/blendEventAndWithinLevel.py):
  - Synthesizes the 4-way event-level propensity logit blend (`0.827426` base + V2 stacker event mean + Dedicated Event Propensity Model + 11-way Choice Hurdle) with variance-matched within-slate micro-refinements and monotonic empirical CTR scale calibration (`mean = 0.06048`).

---

## Reproduce

```bash
/Users/joshan/dev/Phase\ 1/src/.venv/bin/python src/mfOofEventLevelBlendV2/runPipeline.py
```

