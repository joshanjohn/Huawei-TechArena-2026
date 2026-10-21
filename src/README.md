# TechArena 2026 – Phase 1: Click Prediction

Predict the click probability of every candidate row in `data/evaluation.csv`. Submissions are ranked by **ROC AUC** (pooled over all rows). Task details: [`../INSTRUCTIONS.md`](../INSTRUCTIONS.md).

## Result

| Method | Local validation AUC |
|---|---|
| Constant (example submission) | ~0.50 |
| Starter solution (CTR + co-click) | ~0.61 |
| **This solution** | **~0.812** |

Validation = fit on the first 6 days of training, test on each user's first event in the last day (same shape as the official evaluation).

## Project layout

```
Phase 1/
├── INSTRUCTIONS.md          # task description
├── CONTEXT.md               # compact project context (keep updated)
├── data/                    # train.csv, evaluation.csv, example_submission.csv
├── submission.csv           # generated output
└── src/
    ├── main.py              # complete solution
    ├── starter_solution.py  # organiser's baseline
    ├── simple.ipynb         # EDA notebook
    ├── twoStageHybridSolution.ipynb # Two-Stage Hybrid GBDT solution
    ├── pyproject.toml       # dependencies (uv)
    └── README.md
```

## Data in short

- **Event** = one user shown 10 candidate items; **row** = one candidate.
- At most one click per event (63% of events have one, 37% none; CTR 6.29%).
- `history_item_ids` = the user's latest ≤20 clicks before the event.
- Training: 686,824 events (2025-01-20 → 2025-01-27). Evaluation: 52,939 events, one per user; 2.7% of users never appear in training, 1.3% have an empty history.

## Approach

Exploration of the synthetic data showed:

1. Item/user click rates alone are weak (AUC ≈ 0.55). Repeating an item from the user's history is strong (CTR 27% vs 5.7%).
2. The click matrix has a clear low-rank taste structure, but a plain SVD is polluted by *exposure* components (what the recommender chose to show).
3. Subtracting a scaled impression matrix (≈ global CTR) removes the exposure components and leaves **9 clean taste dimensions** (a sharp drop in singular values after the 9th).

Pipeline (all in [`main.py`](main.py)):

1. **Load** – stream CSVs with a CSV parser, decode history JSON, keep ids as text then encode to integers.
2. **Positives** – clicks + history clicks (warm-up history of each user's first event; for unseen users, their evaluation history). Repeat clicks damped: `1 + 0.35·ln(count)`.
3. **Impressions** – every shown candidate per user, capped at 2.
4. **SVD** – `svds` of `D_user · (positives − 0.0629·impressions) · D_item` with degree smoothing, `k = 9`.
5. **Score** – cosine similarity between item vector and a blend (35% SVD user vector, 65% user vector folded in from their own clicks).
6. **Output** – monotonic logistic mapping to `[0, 1]`; only ranking matters for AUC.

Users with no data at all get a neutral score (0 → same probability for all their candidates).

## Setup & run

Requires Python ≥ 3.14, `numpy`, `scipy` (both BSD licensed).

```bash
cd src
uv sync                          # or: python3 -m pip install numpy scipy

python3 main.py --validate       # chronological validation, prints ROC AUC
python3 main.py                  # writes ../submission.csv
python3 main.py --data-dir ../data --out ../submission.csv --components 9
```

Runtime ≈ 1 minute (CSV parsing dominates), peak memory a few GB.

## Submission checks (done automatically)

- Header is exactly `rowid,predicted_probability`.
- One row per evaluation `rowid`: no missing, duplicate or unknown ids; original order kept.
- Every value finite and within `[0, 1]`.

## Code map (`main.py`)

| Section | Functions |
|---|---|
| Config | `ModelConfig` (all hyper-parameters) |
| Loading | `IdEncoder`, `EventTable`, `loadEvents`, `parseHistory` |
| Matrices | `buildPositiveMatrix`, `buildImpressionMatrix`, `historyPairs`, `clickPairs` |
| Model | `fitLatentModel`, `scoreEvents`, `scoresToProbabilities`, `trainAndScore` |
| Evaluation / output | `rocAuc`, `runValidation`, `writeSubmission`, `verifySubmission` |

## Ideas to improve

- Learn per-dimension weights / a small ranking model on top of the cosine scores.
- Use history timestamps and time buckets (no clear signal found so far).
- Tune `k`, damping and exposure weights jointly with cross-validation.
- Explicit logistic matrix factorisation (tried; ≈ +0.0003 AUC, not worth the complexity).
