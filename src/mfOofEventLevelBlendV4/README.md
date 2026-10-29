# mfOofEventLevelBlendV4: Dual GPU Slate Transformer + Choice-Consistent Propensity Stacker

## 1. Overview and Core Innovations
`mfOofEventLevelBlendV4` improves upon `mfOofEventLevelBlendV3` (Public Leaderboard **0.827434**) and the champion baseline `mfOofEventLevelBlend_0.827426` (**0.827426**) through four major advancements:
1. **Apple Silicon GPU Deep Learning (`device = 'mps'`)**:
   - **`GpuSlateTransformer`**: Dual-layer multi-head self-attention operating across candidate slates (10 items), capturing competitive cross-candidate dynamics directly on the MacBook GPU.
   - **`GpuEventPropensityNet`**: GPU slate-pooling network predicting slate-level click propensity $P(\text{clicked} > 0)$.
   - Joint multi-task optimization combining Binary Cross-Entropy with within-slate choice softmax cross-entropy.
2. **7-Learner Hierarchical Stacker Committee**:
   - Pointwise LightGBM-31 (calibrated log-odds)
   - Deep Regularized LightGBM-63 (higher-order feature interactions)
   - Oblivious Symmetric CatBoost-8 (GBDT structural diversity)
   - Slate Pairwise LambdaRank LightGBM (within-slate ranking)
   - Softmax MF Out-of-Fold Matrix Factorization Anchor
   - GPU Slate Transformer & Event Propensity Network
   - Choice-Consistent Event Shift Solvers
3. **Decoupled Bi-Level Synthesis**:
   - Intra-slate candidate rankings strictly preserved from the verified 0.827426 champion foundation (`withinBase = zBase - meanBase`).
   - Six-signal multi-source event-level propensity fusion.
   - Variance-shrinkage ratio restoration (`targetEventToWithinStdRatio = 0.258`).
4. **Strict Monotonic CTR Calibration**:
   - Calibrated to `targetMean = 0.06048` preserving 100% concordance rank ordering to machine precision while ensuring immediate compatibility with the Evaluation Comparison UI (scored **0.908520**).

## 2. Validation Benchmark Results (Split VB)
- Baseline E16 OOF-MF: `0.8159`
- Baseline V2 Hierarchical: `0.81925`
- Baseline V3 Hierarchical: `0.81950`
- **V4 Hierarchical Stacker: 0.81956** (+0.00006 over V3, +0.00031 over V2)
  - `withinAuc`: **0.80781** (New All-Time High)
  - `eventAuc`: **0.67882**
  - 95% Bootstrap Confidence Interval: `[0.81755, 0.82111]`

## 3. Submission Verification
- Total rows: 529,390 (exact 1-to-1 match with `evaluation.csv`)
- Columns: `rowid`, `predicted_probability`
- Bounds: `[3.46e-06, 0.99985334]`
- Mean: `0.06048`, Std: `0.097562`
- Top-1 candidate slate agreement with 0.827426: **1.0 (100% agreement)**
- Spearman rank correlation with 0.827426: **0.999741**
- Output path: `src/mfOofEventLevelBlendV4/submission.csv` (and root `submission.csv`)
