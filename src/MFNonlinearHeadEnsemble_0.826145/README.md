# MF + nonlinear choice head ensemble — public LB 0.826145

Team HalluciNation, submission v9. Global ROC AUC 0.826145 on the public leaderboard. On a local test that mirrors the evaluation protocol (each user's first event after a cutoff) it scores 0.8252.

## What the data turned out to be
- **Static taste, about 14 dimensions.** Clicks come from a user-taste × item-attribute model of about 14 latent dimensions, and taste does not drift over the week.
- **Popularity-drawn candidates.** The 10 candidates in each event are random draws weighted by popularity. The slate itself carries no information about the user.
- **One click at most.** A per-user "no click" option competes with the candidates, as in a softmax choice.
- **Repeat clicks.** Items the user clicked before get clicked again much more often.
- **Nonlinear preference along fixed axes.** The axes found by ICA (independent component analysis) are meaningful. Along each one, users in the middle are penalised for items at either extreme, and users at an end prefer matching items. A plain dot product cannot represent this.

## Pipeline (see `run_all.sh`)
1. **Data conversion.** `convert.py` encodes the CSVs as integers and parses each history once per event.
2. **Base MF** (`mf.py`). A conditional-logit matrix factorisation with a softmax over the 10 candidates plus a per-user null logit. It is initialised from an SVD of the click matrix. Warm-up history clicks are added as pseudo-events, with popularity negatives resampled every epoch. Regularisation is a frequency-scaled L2 (exponent ν = 0.5).
   - **"both" base, the strongest:** the SVD is taken of the click matrix with rows and columns normalised by the square root of their counts (`--initw both`).
   - **Out-of-fold folds:** five event folds per base (`--world/--fold`). Each held-out event's own click is removed from the SVD start so it cannot leak.
3. **Nonlinear head** (`head.py`, `headoof2.py`, `headonly.py`). Fold embeddings are mapped linearly into one shared ICA basis, so dot products are preserved and the basis is consistent across folds. A small network then scores the slate plus a no-click option. Its inputs are:
   - per-axis interaction functions g(u_k, v_k);
   - a cross-axis MLP;
   - propagated vectors: each item's clickers' mean taste, each user's full-click mean, two-hop versions, and the mean taste of users who saw an item without clicking it;
   - a "no click" MLP.
4. **LightGBM stacker** (`finalhead3.py` for the bin and cosine bases, `finalhead4.py` for any single base). It trains on all out-of-fold rows, using MF scores, history similarities, exposure and repeat counts, the ICA-basis embedding interactions, and the nested out-of-fold head outputs.
5. **Listwise head with all row features** (`headx2.py`), and a **frozen-head embedding refit** (`e2e.py`).
6. **Blend** (`blend.py`). v9 = 0.35 × v8 (bin/cosine pipeline) + 0.65 × the mean of the four both-base components.

## Local validation (first event per user after the day-5 cutoff)

| Model | AUC |
|---|---|
| Plain MF | 0.8044 |
| Head on bin base | 0.8215 |
| Head on both base | 0.8237 |
| Both-base stack | 0.8245 |
| Both-base listwise head | 0.8249 |
| v9 blend | **0.8252** |

## What did not help
A sequence transformer (SASRec-style), a LightGCN base, Bayesian MF (variational and SGLD), Laplace posteriors, distance or kernel utilities, joint end-to-end training, 10 folds instead of 5, seed bagging, and importance weighting all failed to improve the score. So did repeat, skip, exposure and time-context features beyond those listed above.

Requirements: numpy, scipy, scikit-learn, torch (MPS or CUDA), lightgbm, pyarrow.
