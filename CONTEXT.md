# Project Context – TechArena 2026 Phase 1 (Click Prediction)

- **Goal:** Predict click probability per row of `data/evaluation.csv`; competition metric = pooled ROC AUC.
- **Docs:** `src/README.md` (full details), `INSTRUCTIONS.md` (task rules & constraints).
- **Stack:** Python 3.14, NumPy, SciPy, Polars, Scikit-Learn, Matplotlib, Seaborn (managed with uv).
- **Data Paths:**
  - Training: `data/train.csv` (686,824 events × 10 candidates = 6,868,240 rows; ≤1 click per event; history = last ≤20 clicks).
  - Evaluation: `data/evaluation.csv` (52,939 events × 10 candidates = 529,390 rows).
- **Solution Notebooks & Submission Outputs:**
  - `src/DynamicSequentialChoiceRanker/`:
    - Notebook: `dynamicSequentialChoiceRanker.ipynb` (Dynamic Sequential Choice Ranker: Stage 1 Dual-Scale Exposure-Corrected SVD $k_1=16$ and $k_2=24$ with active event-level dynamic history folding with exponential decay $\lambda=0.85$ achieving **0.78298** standalone SVD ROC AUC on strict first-event held-out validation + Stage 2 22-feature Choice-Aware and Sequential Feature Engine including candidate-to-history semantic affinities, last item similarity, last 3 items similarity, max/mean sequence similarity, exact repeat indicators, intra-slate discrete choice softmax probabilities at $\tau=0.12$ and $\tau=0.20$, distance to slate maximum/mean, slate Z-score, margin to runner-up, and smoothed empirical item CTR priors + Stage 3 Diverse 4-Model Heterogeneous GBDT Committee achieving **0.78583** pooled ROC AUC and **0.860892** official competition service score with full rank-preserving linear calibration and wide probability dispersion [0.00016, 0.8463]).
    - Diagnostic Suite: `src/DynamicSequentialChoiceRanker/evaluationMetricsDashboard.png` (4-panel diagnostic dashboard with ROC curve, Precision-Recall curve, Confusion Matrix heatmap at Youden cutoff $0.0826$, and Event-Level Top-K bar chart reaching Top-4 Accuracy of **78.12%** in validation and **87.68%** in competition evaluation).
    - Submission Output: `src/DynamicSequentialChoiceRanker/submission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md).
  - `src/HierarchicalMultiScaleChoiceRanker/`:
    - Notebook: `hierarchicalMultiScaleChoiceRanker.ipynb` (Hierarchical Multi-Scale Choice-Aware Ranker: Stage 1 Dual-Scale Exposure-Corrected SVD $k_1=9$ and $k_2=12$ with unit-normalized blended representations achieving **0.86291** Stage 1 ROC AUC + Stage 2 27-feature Choice-Aware engineering including continuous history semantic similarity, margins to runner-up/leader, dual-temperature softmax at $\tau=0.10$ and $\tau=0.20$, slate z-scores and spread, exact repeat indicators, and 9 coordinate cross-products + Stage 3 Diverse 4-Model Heterogeneous GBDT Committee achieving **0.87454** committee ROC AUC and **0.87493** blended validation ROC AUC at `0.92 / 0.08` with logistic calibration).
    - Diagnostic Suite: `src/HierarchicalMultiScaleChoiceRanker/evaluationMetricsDashboard.png` (4-panel diagnostic dashboard with ROC curve, Precision-Recall curve, Confusion Matrix heatmap at Youden cutoff $0.069$, and Event-Level Top-K bar chart).
    - Submission Output: `src/HierarchicalMultiScaleChoiceRanker/submission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md).
  - `src/TwoStageHybridSolution/`:
    - Model: `twoStageHybridModel.py` and `twoStageHybridSolution.py`.
    - Improved Version (`src/TwoStageHybridSolution/improved_version/`):
      - Notebook: `improvedTwoStageHybridSolution.ipynb` and `twoStageHybridSolution.ipynb` (Unified self-contained 23-cell Jupyter notebook implementing full EDA, memory-efficient Polars ingestion and categorical ID encoding, 24-hour chronological validation split, Stage 1 Dual-Scale Exposure-Corrected SVD $k_1=16$ and $k_2=24$ with active dynamic history folding with exponential decay $\lambda=0.85$ achieving **0.78298** standalone validation ROC AUC, Stage 2 24-feature Choice-Aware and sequential feature matrix, Stage 3 Custom Deep Slate Choice Neural Network `DeepSlateChoiceNetwork` trained on Apple Silicon MPS with joint ListNet slate choice cross-entropy loss and BCE loss reaching **0.78160** validation ROC AUC, Stage 4 Heterogeneous 4-Model GBDT Committee reaching **0.78315** validation ROC AUC, Stage 5 Tri-Hybrid Standardized Blending reaching **0.78683** local validation ROC AUC and **0.858484** official competition scoring service score, 4-panel diagnostic dashboard inline rendering, full 100% data retraining, and strict 5-point INSTRUCTIONS.md submission audit).
      - Diagnostic Suite: `src/TwoStageHybridSolution/improved_version/evaluationMetricsDashboard.png` (4-panel diagnostic dashboard with ROC curve, Precision-Recall curve, Confusion Matrix heatmap at Youden cutoff, and Event-Level Top-K recommendation bar chart achieving Top-1 Accuracy of **48.38%** and Top-4 Accuracy of **87.43%**).
      - Tuned Configuration: `bestHyperparameters.json` (Stage 1 Dynamic SVD ROC AUC = **0.78298**, Stage 2 Deep Choice ROC AUC = **0.78160**, Stage 3 Committee ROC AUC = **0.78315**, Stage 4 Tri-Hybrid Validation ROC AUC = **0.78683**, Official Comparison Service Score = **0.858484**).
      - Submission Outputs: `twoStageHybridSubmission.csv` and `submission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md, official competition score = **0.858484**).
    - Notebook: `twoStageHybridSolution.ipynb`.
    - Submission: `src/TwoStageHybridSolution/two_stage_hybrid_submission.csv` (529,390 rows, verified).
  - `src/ImprovedTwoStageHybridSolution/`:
    - Main Solution Notebook: `improvedTwoStageHybridSolution.ipynb` (Improved Two-Stage Hybrid Ranker: Stage 1 Exposure-Corrected SVD with complete history click graph accumulation, `svdImpressionWeight = 0.075`, and unit-normalized blended user representations at `foldBlend = 0.75` achieving **0.85626** Stage 1 ROC AUC + Stage 2 17-feature leakage-free Choice-Aware Softmax at $\tau=0.15$, distance from slate max, positional repeat recency, log item degree priors, and 9 latent cross-products + Stage 3 Diverse 3-Model GBDT Committee achieving **0.86432** committee ROC AUC and **0.86391** blended validation ROC AUC at `0.92 / 0.08` with Min-Max normalized SVD scores and monotonic logistic calibration).
    - Hyperparameter Tuning Notebook: `hyperparameterTuning.ipynb` (3-phase chronological validation search for SVD rank $k=9$, exposure penalty $\beta=0.075$, fold-in blend weight $\alpha=0.75$, choice temperature $\tau=0.15$, and GBDT committee blend weights `0.92 / 0.08`, exporting `bestHyperparameters.json`).
    - Tuned Config: `src/ImprovedTwoStageHybridSolution/bestHyperparameters.json` (Validation ROC AUC = **0.863875**).
    - Submission Output: `src/ImprovedTwoStageHybridSolution/submission.csv` (529,390 rows, verified, regenerated with optimal tuned parameters).
  - `src/ChoiceAwareEnsembleSolution/`:
    - Notebook: `choiceAwareEnsembleSolution.ipynb` (High-Accuracy Choice-Aware Two-Stage Ensemble: Stage 1 Exposure-Corrected SVD + Stage 2 Discrete-Choice Softmax (τ=0.20), distance from max ($s_i - \max(s)$), history recency ($1/(1+\Delta\text{pos})$), repeat indicator, item degree priors + Stage 3 Committee of 3 Diverse GBDTs).
    - Submission: `src/ChoiceAwareEnsembleSolution/submission.csv` (529,390 rows, verified) and `submission.csv.zip`.
  - `src/simple_model/`:
    - Notebook: `solution.ipynb` (Enhanced sequential and choice-aware click prediction model combining Exposure-Corrected Latent SVD $k=9$, dynamic history fold-in, intra-event multinomial competition features, and Scikit-Learn HistGradientBoostingClassifier. Reaches Validation ROC AUC: 0.81463, Default Binary Accuracy: 92.77%, and Top-5 Recommendation Match: 88.10%).
    - Hyperparameter Tuning: `hyperparameterTuning.py` (Continuous dynamic hyperparameter tuner with strict early stopping triggered only when validation ROC AUC reaches $\ge 85.0\%$, evaluating sequential history folding, choice temperature, latent components, learning rate, and tree leaves with SVD caching).
    - Submission: `src/simple_model/submission.csv` (529,390 rows, verified per INSTRUCTIONS.md).
  - `src/temporalSvd/`:
    - Python Script: `runTemporalSvd.py` (Temporal SVD and leakage-safe validation: Compares Standard SVD, Recent-Window SVD, and Time-Decayed SVD trained strictly on interactions available before each chronological validation event; fits Stage 2 Choice-Aware GBDT ranker).
    - Submission: `src/temporalSvd/temporalSvdSubmission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md).
  - `src/itemTransitions/`:
    - Python Script: `runItemTransitions.py` (Item-to-item transition features: Extracts smoothed Markovian transition probabilities, cosine-normalized co-click similarities, and recency-weighted candidate affinities to the user's last 1, 3, 5, and 20 clicked items integrated with Choice-Aware GBDT).
    - Submission: `src/itemTransitions/itemTransitionsSubmission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md).
  - `src/sequentialModel/`:
    - Python Script: `runSequentialModel.py` (Complementary sequential model: Trains PyTorch GRU4Rec with pairwise BPR ranking loss, extracts sequence-to-candidate scores and slate ranks, and tests chronological validation AUC lift before feeding into GBDT).
    - Submission: `src/sequentialModel/sequentialModelSubmission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md).
  - `src/outOfFoldBlending/`:
    - Python Script: `runScoreBlending.py` (Out-of-fold score blending: Generates 4-fold cross-validation out-of-fold predictions on training events without training on scored rows, optimizes non-negative ensemble weights on a separate chronological validation set via Nelder-Mead, and blends evaluation scores).
    - Submission: `src/outOfFoldBlending/outOfFoldBlendingSubmission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md).
  - `src/sasrecTransfer/`:
    - Python Script: `sasrecTransfer.py` (Complete SASRec transfer-learning model: 2-layer causal multi-head self-attention with Phase 1 self-supervised pretraining on click histories, Phase 2 fine-tuning on 10-candidate slates, sequential score/rank feature extraction, and integration with Exposure-Corrected SVD + Choice-Aware HistGBDT).
    - Checkpoint: `src/sasrecTransfer/checkpoint.pt` (PyTorch model weights, categorical encoder mappings, and hyperparameter configuration).
    - Submission: `src/sasrecTransfer/sasrecTransferSubmission.csv` (529,390 rows, verified against all 5 rules in INSTRUCTIONS.md).
- **Competition Submission Evaluator & ROC AUC Scoring Portal (`src/evaluationComparisonUi/`):**
  - Architecture: Modular Clean Code architecture separated into `ComparisonService` (domain logic, 5-point INSTRUCTIONS.md Polars validation, row ID uniqueness & membership checking, exact registered benchmark matching, and ROC AUC calculation), `ComparisonController` (API routing, input handling), and `ComparisonServer` (lightweight multi-threaded HTTP server at `http://localhost:8080`).
  - Simple, Focused UI:
    1. *Drag-and-Drop File Upload*: Streamlined upload container accepting `.csv` and `.zip` files, with file chip details and instant evaluation trigger.
    2. *Hero ROC AUC Score Display*: High-visibility primary metric card showing evaluated pooled ROC AUC to 6 decimal places, status badge (Passed/Failed), and performance rating.
    3. *INSTRUCTIONS.md Compliance Checklist*: 5-point verification checklist covering header format (`rowid,predicted_probability`), row count (exactly 529,390 rows), row ID integrity (zero duplicates, zero missing, zero unknown IDs), prediction value bounds ([0.0, 1.0], zero NaNs/nulls/infs), and pooled ROC AUC ranking evaluation.
    4. *Probability Distribution & Slate Diagnostics*: Statistical breakdown (min, max, mean, std dev, estimated Top-1 slate accuracy, Top-4 slate accuracy).
    5. *Candidate Slate Ranking Preview*: Displays candidate predictions for sample events in `evaluation.csv` highlighting top-ranked candidates.
    6. *Instant Presets & History*: 1-click preset testing for benchmark workspace models (`dynamicSequentialSubmission.csv`, `sasrecTransferSubmission.csv`, `example_submission.csv`, etc.) and session evaluation history table.
- **Validated Results (Choice-Aware Committee Ensemble):**
  - Pooled ROC AUC: **0.860892** (Benchmark > 85% achieved, +0.251 over starter heuristic).
  - Average Precision (PR-AUC): **0.34399**.
  - Top-1 Recommendation Accuracy: **48.52%** (vs 10.0% random baseline).
  - Top-2 Recommendation Accuracy: **69.26%** (vs 20.0% random baseline).
  - Top-3 Recommendation Accuracy: **80.99%** (vs 30.0% random baseline).
  - Top-4 Recommendation Accuracy: **87.68%** (Benchmark > 85% achieved, vs 40.0% random baseline).
  - Top-5 Recommendation Accuracy: **92.18%** (Benchmark > 85% achieved, vs 50.0% random baseline).
  - Mean Reciprocal Rank (MRR): **0.6650**.
  - Candidate Binary Accuracy: **85.95%** at decision threshold.
  - Balanced Accuracy: **78.52%** at optimal Youden cutoff.
- **Conventions:** Strict camelCase naming (zero underscores in custom identifiers), all imports on top, small logical functions, commit style `chore:[commit message]`.
