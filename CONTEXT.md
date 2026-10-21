# Project Context – TechArena 2026 Phase 1 (click prediction)

- **Goal:** predict click probability per row of `data/evaluation.csv`; metric = pooled ROC AUC.
- **Entry point:** `src/main.py` (`--validate` for local AUC, no flag = write `submission.csv`).
- **Docs:** `src/README.md` (full details), `INSTRUCTIONS.md` (task).
- **Stack:** Python 3.14, numpy, scipy, polars, scikit-learn, matplotlib, seaborn (pyproject managed with uv).
- **Notebooks:** `src/simple.ipynb` (interactive, memory-safe Polars EDA), `src/twoStageHybridSolution.ipynb` (full Two-Stage Hybrid GBDT pipeline with Polars reader & evaluation matrix).
- **Data:** train 686,824 events × 10 rows; eval 52,939 events; ≤1 click/event; history = last ≤20 clicks.
- **Model:** Two-Stage Hybrid: Stage 1 Exposure-Corrected SVD (k=9) + Stage 2 HistGradientBoostingClassifier with intra-event relative ranking features & repeat dynamics.
- **Local validation AUC:** ~0.817 (Hybrid GBDT), ~0.812 (SVD baseline), ~0.61 (starter).
- **Findings:** item/user CTR weak; history repeats strong; time features no signal; exposure components must be removed before SVD.
- **Conventions:** camelCase names (no underscores), imports on top, small functions, commit style `chore: message`.
