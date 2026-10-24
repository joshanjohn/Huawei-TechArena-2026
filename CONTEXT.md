# Application Context & Architecture Registry

## 1. Overview
This repository contains the end-to-end machine learning solution and evaluation comparison platform for **Huawei TechArena 2026 Phase 1: Click Prediction**.
- **Dataset Scale**: 6,868,240 training candidate rows across 686,824 events (10 candidates per event).
- **Target Task**: Predict continuous click probabilities in [0.0, 1.0] for all 529,390 candidate rows in `data/evaluation.csv`.
- **Primary Competition Metric**: Pooled ROC AUC across all evaluation rows.
- **Data Mechanics**: In 37.1% of recommendation events, zero items are clicked. In 62.9% of events, exactly one candidate is clicked.

---

## 2. Solutions & Models

### Model: LightGBM Slate Ranker (`src/lightGbmSlateRanker.ipynb`)
- **Location**: `src/lightGbmSlateRanker.ipynb`
- **Submission Output**: `src/lightGbmSubmission.csv`
- **Architecture**:
  1. **High-Throughput Polars Ingestion**: Uses `pl.scan_csv` with `gather_every(10)` event compression, reducing string JSON parsing by 90% and loading memory to under 120 MB.
  2. **Stage 1 Exposure-Corrected SVD**: Degree-normalized residual matrix ($P - 0.0629 \cdot I$) with $k=9$ orthogonal components to isolate intrinsic user taste from system exposure artifacts.
  3. **Stage 2 Slate Feature Engineering**:
     - Repeat consumption dynamics ($5.0\times$ empirical lift for historical items).
     - Intra-slate relative competition (differences from slate maximum and mean).
     - Intra-slate softmax choice probabilities.
     - 9-dimensional latent coordinate dot products.
  4. **Model Architectures Tested**:
     - **Model A**: LightGBM Binary Classifier trained on all candidate rows (includes zero-click events). Validation ROC AUC: **0.81641**.
     - **Model B**: Conditional Slate Ranker trained exclusively on clicked events.
     - **Model C**: Hierarchical Decomposition: $P(\text{candidate}) = P(\text{event}) \times P(\text{winner} \mid \text{event})$.
     - **Winning Model**: Standalone Model A achieves the highest pooled ROC AUC on the leakage-free chronological validation split.
  5. **Compliance**: 100% verified against all 5 rules in `INSTRUCTIONS.md` (exact header `rowid,predicted_probability`, 529,390 rows, range [0, 1], zero duplicates/missing values).

---

## 3. Evaluation Comparison Platform (`src/evaluationComparisonUi`)
- **Port**: 8080 (`http://localhost:8080`)
- **Controller**: `src/evaluationComparisonUi/comparisonController.py`
- **Domain Service**: `src/evaluationComparisonUi/comparisonService.py`
- **Server Entrypoint**: `src/evaluationComparisonUi/comparisonServer.py`
- **Frontend**: `src/evaluationComparisonUi/index.html` (pure HTML/CSS/JS, glassmorphism, responsive, zero external frameworks).
- **Features**: Unlimited submission uploads, 5-point automated verification against `INSTRUCTIONS.md`, ROC AUC scoring, side-by-side metric comparison, distribution statistics.

---

## 4. Key Coding Standards & Conventions
- **Naming Convention**: Strictly zero underscores (camelCase / PascalCase only).
- **Imports**: All imports located exclusively at the top of code files and cells.
- **Git Commit Pattern**: `chore:[commit message]`.
- **License Compliance**: MIT or Apache licensed libraries only.
