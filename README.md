# Predicting Apply Rate for a Job Search Agency — v2 (2026 refresh)

Predict whether a user who viewed a job listing will click **apply**, from
query–listing relevance scores (TF-IDF proximities), popularity scores,
city match, and job age. Train on Jan 21–26, 2018; test on Jan 27, 2018 —
a strict time split, as the original brief required.

## Results (test day: 116,526 views, 9.08% apply rate)

| Model | ROC-AUC | PR-AUC | Log-loss |
|---|---|---|---|
| Logistic regression | 0.5864 | 0.1373 | 0.2992 |
| HistGradientBoosting (7 features) | 0.6076 | 0.1468 | 0.2974 |
| **HistGradientBoosting + class_id target encoding** | **0.6229** | **0.1560** | **0.2953** |

Calibration is close across deciles (top decile: predicted 17.8%, actual
19.0%; bottom: 4.4% vs 5.0%) — see `results/metrics.json`.

## What was wrong in v1 (2019 notebook)

1. **Test leakage in tuning:** the Bayesian hyperparameter search was fit on
   `X, y` built from the *full* dataset, including the Jan 27 test day.
   Model selection saw the test set.
2. **Dedup before split:** duplicates were dropped across the whole dataset
   before the time split, so identical rows could not appear in both —
   flattering the test score.
3. **Part 2 never done:** the brief asked whether `class_id` segmentation
   helps; the notebook dropped the column.
4. **AUC only**, on a 9% base-rate problem, with no PR-AUC or calibration.
5. Committed `.ipynb_checkpoints/` (including two 1.8 MB copies).

Despite the leakage, v1's best (stacking) scored ROC-AUC **0.5848**. The
honest v2 beats it by ~4 points, mostly from better features and the
class_id encoding.

## v2 approach

- Dedup inside the training window only; test day scored as it arrived
  (1,006,087 train rows, 8.93% apply).
- Missingness indicators for TF-IDF/city_match instead of silent imputation;
  `main_title_tfidf` interaction and `log1p(job_age_days)`.
- **class_id:** smoothed target encoding (m=100), out-of-fold on train,
  full-train map for test, unseen classes → global rate. Worth **+0.015 AUC**
  — job-title class carries real signal beyond the relevance scores, but a
  per-class model would starve on rare classes; encoding shares strength.
- No tuning on test; fixed, regularized hyperparameters.

## Run

```bash
pip install -r requirements.txt
python train.py   # data: Apply_Rate_2019.csv (Git LFS, 98 MB)
```

## Honest limits

AUC 0.62 is modest: seven relevance/popularity scores can only explain so
much of an apply decision — salary, company, and the user's history aren't
in the data. PR-AUC 0.156 vs a 0.091 base rate is the realistic framing:
the model lifts precision ~1.7× over random ranking.
