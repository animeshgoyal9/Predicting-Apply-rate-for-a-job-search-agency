"""Predict apply rate — v2 (2026 refresh).

Fixes vs the 2019 notebook:
- Hyperparameter search no longer fits on the full dataset (the notebook's
  BayesSearchCV was fit on X, y built from ALL rows, including the Jan 27
  test day — test leakage in model selection).
- Deduplication happens inside the training window only; the test day is
  scored exactly as it arrived.
- Part 2 of the original brief is actually done: class_id enters as a
  smoothed, out-of-fold target encoding fit on train only.
- Reports ROC-AUC, PR-AUC (base rate ~9%), log-loss and calibration,
  not AUC alone.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
FEATURES = ["title_proximity_tfidf", "description_proximity_tfidf", "main_query_tfidf",
            "query_jl_score", "query_title_score", "city_match", "job_age_days"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["title_proximity_tfidf", "description_proximity_tfidf"]:
        df[c] = df[c].fillna(0.0)
        df[c + "_missing"] = (df[c] == 0).astype(float)
    df["city_match_missing"] = df["city_match"].isna().astype(float)
    df["city_match"] = df["city_match"].fillna(-1.0)
    df["main_title_tfidf"] = df["title_proximity_tfidf"] * df["main_query_tfidf"]
    df["log_job_age"] = np.log1p(df["job_age_days"].clip(lower=0))
    return df


def target_encode(train: pd.DataFrame, test: pd.DataFrame, col="class_id", m=100.0):
    """Smoothed target encoding: OOF for train rows, full-train map for test."""
    global_rate = train["apply"].mean()
    stats = train.groupby(col)["apply"].agg(["sum", "count"])
    smoothed = (stats["sum"] + m * global_rate) / (stats["count"] + m)
    test_enc = test[col].map(smoothed).fillna(global_rate).to_numpy()
    train_enc = np.full(len(train), global_rate)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    y = train["apply"].to_numpy()
    for fit_idx, hold_idx in skf.split(train, y):
        s = train.iloc[fit_idx].groupby(col)["apply"].agg(["sum", "count"])
        sm = (s["sum"] + m * global_rate) / (s["count"] + m)
        train_enc[hold_idx] = train.iloc[hold_idx][col].map(sm).fillna(global_rate)
    return train_enc, test_enc


def evaluate(name, y, p):
    return {"model": name, "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "log_loss": round(float(log_loss(y, p)), 4)}


def main():
    df = pd.read_csv(ROOT / "data" / "Apply_Rate_2019.csv", parse_dates=["search_date_pacific"])
    train = df[df["search_date_pacific"] < "2018-01-27"].drop_duplicates()
    test = df[df["search_date_pacific"] == "2018-01-27"]
    train, test = add_features(train), add_features(test)
    print(f"train {len(train):,} rows ({train['apply'].mean():.2%} apply) | "
          f"test {len(test):,} rows ({test['apply'].mean():.2%} apply)")

    feats = FEATURES + ["title_proximity_tfidf_missing", "description_proximity_tfidf_missing",
                        "city_match_missing", "main_title_tfidf", "log_job_age"]
    results = []

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
    lr.fit(train[feats], train["apply"])
    results.append(evaluate("Logistic regression", test["apply"], lr.predict_proba(test[feats])[:, 1]))

    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=None,
                                         max_leaf_nodes=31, min_samples_leaf=200, random_state=0)
    hgb.fit(train[feats], train["apply"])
    p = hgb.predict_proba(test[feats])[:, 1]
    results.append(evaluate("HistGradientBoosting (7 features)", test["apply"], p))

    tr_enc, te_enc = target_encode(train, test)
    train2 = train.assign(class_id_te=tr_enc)
    test2 = test.assign(class_id_te=te_enc)
    hgb2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=None,
                                          max_leaf_nodes=31, min_samples_leaf=200, random_state=0)
    hgb2.fit(train2[feats + ["class_id_te"]], train2["apply"])
    p2 = hgb2.predict_proba(test2[feats + ["class_id_te"]])[:, 1]
    results.append(evaluate("HistGradientBoosting + class_id target encoding", test["apply"], p2))

    # Calibration of the best model in deciles
    cal = pd.DataFrame({"y": test["apply"].to_numpy(), "p": p2})
    cal["decile"] = pd.qcut(cal["p"], 10, duplicates="drop")
    calibration = cal.groupby("decile", observed=True).agg(
        mean_pred=("p", "mean"), actual_rate=("y", "mean"), n=("y", "size")).round(4)
    print(calibration.to_string())

    out = {"train_rows": int(len(train)), "test_rows": int(len(test)),
           "train_apply_rate": round(float(train["apply"].mean()), 4),
           "test_apply_rate": round(float(test["apply"].mean()), 4),
           "results": results,
           "calibration": calibration.reset_index().astype(str).to_dict("records")}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
