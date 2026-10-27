# MF + out-of-fold stack, event-level blend (public LB 0.827426)

`submission.csv` in this folder scored **0.827426** on the public leaderboard.

It comes from two parts:

1. **Base:** `submission_blend_H_v9.csv`, a global rank blend of the `MFNonlinearHeadEnsemble_0.826145` pipeline (v9,
   0.826145) and the "Hellicination" submission. It scored about 0.8266.
2. **TA2 pipeline (this folder):** an independent LightGBM stack over point-in-time features and a full-likelihood MF
   choice model (`E14_final` submission).

**Blend.** Each event keeps the base submission's ordering of its 10 candidates exactly. Only the event-level component
changes: the mean logit per event is mixed 70/30 with the TA2 model's standardised event mean (`src/blend_eventlevel.py`).

## What the TA2 pipeline does
- **`ingest.py`, `encode.py`:** stream the CSVs into parquet and integer-encode users and items.
- **`features.py`:** point-in-time count, recency and repeat features (strictly earlier data only; leak-checked).
- **`cf_features.py`:** rolling point-in-time collaborative-filtering features:
  - "global component" SVD of the click matrix (true taste rank about 16);
  - a choice-likelihood refinement (`refine.py`);
  - a full-likelihood softmax MF (`mf.py`).
- **`mf.py`:** softmax over the 10 candidates plus a per-user no-click option, MAP-regularised.
  - Initialised from the SVD.
  - Trained on labelled events plus about 577k impression-less history clicks, each paired with
    impression-frequency negatives.
  - A row-norm cap of 2.5 keeps rarely seen items from exploding.
- **`oof.py`:** out-of-fold MF features. Five folds; each fold model drops the fold's own clicks from the click log.
- **`train.py`, `predict.py`:** LightGBM stacker. Validation is the first event per user after a cutoff (split VB is
  within ±0.001 of the leaderboard).

| run | VB AUC | notes |
|---|---|---|
| E5 | 0.8002 | SVD + refinement features |
| E9b | 0.8148 | + full-likelihood MF; leaderboard 0.8152 |
| E16 | 0.8159 | + out-of-fold MF features |

## Reproduce
```bash
pip install -r requirements.lock.txt
# Expected layout: train.csv, evaluation.csv and example_submission.csv in the project root; configs/ next to src/.
cd src
python ingest.py && python encode.py
python build_features.py VA VB FINAL --fset base
python cf_features.py --set=5 FINAL          # E9 features (use --set=6 for E10/E11)
python predict.py --exp E11_final --config configs/lgbm_e10.yaml --rounds 990 --blend_mf 0.2
python blend_submission.py --out E14_final --sub E11_final:0.7 --pred E13/holdout_pred_xgboost_FINAL.parquet:0.3
python blend_eventlevel.py --base <path>/submission_blend_H_v9.csv \
       --new ../artifacts/E14_final/submission.csv --b 0.3 --out ../submission.csv
```
`E13` (XGBoost on the same features) comes from
`python train_alt.py --exp E13 --config configs/lgbm_e10.yaml --learner xgboost --splits FINAL --iters 800`.

Seeds are fixed (42 / 0). Running on a 16 GB / 10-core Mac takes about 1–2 h end to end.
