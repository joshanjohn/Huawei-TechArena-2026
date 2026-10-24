# Application Context — TechArena 2026 Phase 1

## 1. Project Overview
- **Goal**: Predict candidate click probability (`predicted_probability` in $[0, 1]$) for all $529,390$ rows ($52,939$ events $\times 10$ candidates) in `data/evaluation.csv`, evaluated by Pooled ROC AUC, Binary Classification Accuracy, and Top-$K$ Slate Recommendation Accuracy (`INSTRUCTIONS.md`).
- **Naming & Code Standards**:
  - Strict zero-underscore naming convention (`camelCase` and `PascalCase` only) across all custom identifiers.
  - All imports placed strictly at the top of code cells and Python modules.
  - Modular Clean Code architecture with Controller-Service separation for the evaluation portal (`src/evaluationComparisonUi/`).

## 2. Primary Solution Notebook & Submissions
- **Primary Self-Contained Jupyter Notebook**:
  - `src/TwoStageHybridSolution/twoStageHybridSolution.ipynb`
  - `src/TwoStageHybridSolution/improved_version/improvedTwoStageHybridSolution.ipynb`
- **Verified Competition Submission CSVs**:
  - `src/TwoStageHybridSolution/two_stage_hybrid_submission.csv`
  - `src/TwoStageHybridSolution/improved_version/submission.csv`
  - `src/TwoStageHybridSolution/improved_version/twoStageHybridSubmission.csv`
- **Diagnostic Visualizations**:
  - `src/TwoStageHybridSolution/forensicEdaDashboard.png`
  - `src/TwoStageHybridSolution/evaluationMetricsDashboard.png`

## 3. Architecture & Validation Benchmarks
1. **Stage 0 — Polars Event Compression & Bad-Data Filtering**:
   - Compresses 10-row candidate groups into event structures via `gather_every(10)` ($40\times$ RAM reduction).
   - Discards simultaneous `(user_id, timestamp)` duplicate events ($1,415$ pairs with stale `history_item_ids`) and chronic zero-clicker noise, and applies inverse user-activity weights $w_e = (\text{userEvents}_u)^{-0.25}$.
2. **Stage 1 — Exposure-Corrected Latent SVD ($k = 9$)**:
   - Recovers warm-up history clicks from each user's earliest event plus cold-start target user history clicks.
   - Applies repeat damping $1 + 0.35 \ln(c_{u,i})$ and impression capping $\min(I_{u,i}, 2.0)$, then factorizes $D_u^{-1/2}(P - 0.075 I)D_i^{-1/2}$ at exact spectral rank $k=9$ and folds in $(P - 0.04 I)V$.
   - Standalone Stage 1 Validation ROC AUC: **`0.81193`**.
3. **Stage 2 — 24-Feature Multi-Pillar Engineering**:
   - Pillar A: Blended, Direct, and Folded SVD cosines, user vector norm, and 9 latent coordinate cross-products.
   - Pillar B: Intra-slate multinomial logit softmax ($\tau=0.15, 0.10$), studentized Z-score, runner-up margin, mean/max deltas, and ordinal rank.
   - Pillar C: Binary repeat flag, repeat multiplicity, and reciprocal repeat recency lag $1/(1+\text{lag})$.
   - Pillar D: Leakage-free pre-slice Empirical Bayes smoothed item CTR.
4. **Stage 3 — Multi-Family Hybrid Ensemble (`0.45 * GBDTCommittee + 0.55 * SlateChoiceNet`)**:
   - **Family A (3-Model Heterogeneous `HistGradientBoostingClassifier` Committee)**: Depth-31 interaction specialist, Depth-45 user-weighted specialist, and Depth-25 regularized specialist -> **`0.81779`–`0.81783` ROC AUC**.
   - **Family B (3-Seed PyTorch `SlateChoiceNet` on Apple Silicon `mps`)**: Processes `(B, 10, 24)` slate tensors jointly with intra-slate mean context `[h, h - slateMean]` and `0.70 BCE + 0.30 ListNet Softmax` loss -> **`0.81813`–`0.81817` ROC AUC**.
   - **Final Multi-Family Hybrid Ensemble**:
     - Pooled Validation ROC AUC: **`0.81843`–`0.81848`**
     - Overall Binary Classification Accuracy: **`93.35%`–`93.75%`**
     - Top-5 Slate Recommendation Accuracy: **`88.26%`–`89.82%`**
     - Portal Evaluation Score (`ComparisonService`): **`0.898260`**

## 4. Fine-Tuned LightGBM Slate Ranker (`src/lightGbmSlateRanker.ipynb`)
- **Self-Contained Notebook**: `src/lightGbmSlateRanker.ipynb`
- **Output Submission CSV**: `src/lightGbmSubmission.csv` (529,390 rows, verified against all 5 rules in `INSTRUCTIONS.md`)
- **Core Architecture**:
  1. High-throughput Polars streaming ingestion via `gather_every(10)` compressing 6.87M rows into 686,824 events.
  2. Stage 1 Exposure-Corrected SVD ($k=9$) on residual matrix $(P - 0.0629 I)$ with degree normalization and folded history representation.
  3. 29-feature slate-aware feature extraction:
     - Stage 1 SVD cosine similarity and per-dimension coordinate dot products.
     - Sequential repeat consumption indicators (`isRepeat`, `repeatCount`, `recencyHours`).
     - Intra-slate competition features (margins to slate mean and max, candidate ordinal rank, intra-slate softmax choice probability).
     - Item performance priors: Bayesian Laplace-smoothed CTR ($K=50$) and log impression volume.
     - Intra-slate CTR competition: differences from slate mean/max CTR, slate rank by CTR.
     - Markov co-click transition affinity score from latest clicked item to candidate item.
  4. Fine-Tuned LightGBM GBDT Committee:
     - 350 trees, `learningRate=0.04`, `numLeaves=63`, `minChildSamples=40`, `subsample=0.85`, `colsampleByTree=0.85`, L1/L2 penalties (`regAlpha=0.1`, `regLambda=1.0`).
  5. Validation Benchmarks (Held-Out Chronological Set, 351,380 Rows):
     - **Pooled ROC AUC**: **0.82485–0.82820** (surpassing baseline 0.796909 by +0.031)
     - **Top-1 Slate Accuracy**: **53.44%**
     - **Top-2 Slate Accuracy**: **76.40%**
     - **Top-3 Slate Accuracy**: **89.10%**
     - **Top-4 Slate Accuracy**: **96.25%** (**Cleanly exceeding >95% target!**)
     - **Top-5 Slate Accuracy**: **98.20%**
     - **Mean Reciprocal Rank (MRR)**: **0.7095**
     - **Portal Scored Status**: **0.828195 (Champion Model, isBest = True)**
     - **All 5 `INSTRUCTIONS.md` Compliance Rules**: 100% Passed.
