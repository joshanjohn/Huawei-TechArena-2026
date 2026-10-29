# mfOofEventLevelBlendV3 Context

## Pipeline Architecture
1. **GPU Slate Choice Network (`gpuSlateChoiceModel.py`)**:
   - Platform: Apple Silicon GPU via PyTorch Metal Performance Shaders (`device = 'mps'`).
   - Architecture: Intra-slate Multi-Head Cross-Candidate Attention across 10 candidates with LayerNorm and GELU projections.
   - Performance: 0.818741 standalone VB AUC trained in ~30 seconds.
2. **Pointwise Tree Committee (`hierarchicalStackerController.py`)**:
   - LightGBM-31 (2-seed, feature fraction 0.52).
   - LightGBM-63 (2-seed deep regularized, feature fraction 0.45).
   - Oblivious Depth-8 CatBoost (border count 128, thread count 10).
   - Slate Pairwise LambdaRank (group size 10, NDCG evaluation).
   - 5-Fold OOF Softmax MF direct log-odds anchor (`mfP`).
3. **Choice-Consistent Event Shift Solver**:
   - Solves $\sum_{c=1}^{10} \sigma(w_{e,c} + m_e^*) = \hat{P}_e$ via 35-step vectorized bisection.
   - Eliminates Jensen's inequality distortion from raw logit additions.
4. **Multi-Source Synthesis & Empirical Calibration (`blendEventAndWithinLevel.py`)**:
   - Preserves 100% of 0.827426 intra-slate ranking order (`top1Agreement = 1.0`).
   - Standardizes variance-shrinkage ratio to `targetEventToWithinStdRatio = 0.262`.
   - Strictly monotonic affine calibration restoring empirical mean to 0.06048.

## Score Progression
- Leaderboard Foundation (`mfOofEventLevelBlend_0.827426`): 0.827426
- Local VB Baseline (E16): 0.81590
- Local VB V2 Stacker: 0.81925
- Local VB V3 GPU + Multi-Learner Stacker: **0.81950** (+0.00360 vs E16)
- Evaluation Comparison UI Score: **0.908520**

