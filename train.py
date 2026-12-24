"""Reproducible binary classification for Kaggle Playground S6E10."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, log_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

SEED = 42
ID = "id"
TARGET = "satisfaction"


def parse_target(s: pd.Series) -> pd.Series:
    """Map only unambiguous labels to positive satisfaction; reject unknowns."""
    if s.isna().any():
        raise ValueError("Target contains missing values.")
    if set(s.unique()).issubset({0, 1}):
        y = s.astype(int)
    else:
        values = s.astype(str).str.strip().str.lower()
        y = values.map({"satisfied": 1, "neutral or dissatisfied": 0, "dissatisfied": 0,
                        "not satisfied": 0, "1": 1, "0": 0, "true": 1, "false": 0})
        if y.isna().any():
            raise ValueError(f"Unknown target labels: {values[y.isna()].unique()}")
        y = y.astype(int)
    if y.nunique() != 2:
        raise ValueError("Both target classes are required.")
    return y


def load_data(data_dir: Path):
    train, test, sample = [pd.read_csv(data_dir / x) for x in
                           ("train.csv", "test.csv", "sample_submission.csv")]
    if not {ID, TARGET}.issubset(train.columns) or ID not in test or TARGET in test:
        raise ValueError("Unexpected train/test schema.")
    if list(sample.columns) != [ID, TARGET]:
        raise ValueError("Sample submission must contain id,satisfaction in that order.")
    for name, frame in (("train", train), ("test", test), ("sample", sample)):
        if frame[ID].isna().any() or frame[ID].duplicated().any():
            raise ValueError(f"{name} IDs must be nonmissing and unique.")
    if set(train[ID]).intersection(test[ID]):
        raise ValueError("Train and test IDs overlap.")
    if set(sample[ID]) != set(test[ID]):
        raise ValueError("Sample and test IDs do not match.")
    features = [c for c in train if c not in (ID, TARGET)]
    if set(features) != set(test.columns) - {ID}:
        raise ValueError("Train and test predictor columns differ.")
    return train, test, sample, features


def feature_engineering(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, label-free features. No statistics learned from test records."""
    x = frame.copy()
    norm = {str(c).strip().lower(): c for c in x.columns}
    def get(name):
        return norm.get(name)
    dep, arr = get("departure delay in minutes"), get("arrival delay in minutes")
    if dep and arr:
        d, a = pd.to_numeric(x[dep], errors="coerce"), pd.to_numeric(x[arr], errors="coerce")
        x["engineered_delay_total"] = d + a
        x["engineered_delay_difference"] = a - d
        x["engineered_any_delay"] = ((d > 0) | (a > 0)).astype(float).where(d.notna() | a.notna())
    rating_names = ["inflight wifi service", "departure/arrival time convenient",
                    "ease of online booking", "gate location", "food and drink", "online boarding",
                    "seat comfort", "inflight entertainment", "on-board service", "leg room service",
                    "baggage handling", "checkin service", "inflight service", "cleanliness",
                    "online support"]
    rating_cols = [get(c) for c in rating_names if get(c)]
    if len(rating_cols) >= 2:
        ratings = x[rating_cols].apply(pd.to_numeric, errors="coerce")
        x["engineered_service_mean"] = ratings.mean(axis=1)
        x["engineered_service_std"] = ratings.std(axis=1, ddof=0)
        x["engineered_service_min"] = ratings.min(axis=1)
        x["engineered_service_max"] = ratings.max(axis=1)
        x["engineered_zero_ratings"] = ratings.eq(0).sum(axis=1)
    return x


def align_types(x, xt):
    """Use train schema; categorical missing token; numeric infinities become missing."""
    numeric = list(x.select_dtypes(include="number").columns)
    categorical = [c for c in x if c not in numeric]
    for frame in (x, xt):
        for c in numeric:
            frame[c] = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for c in categorical:
            frame[c] = frame[c].astype("string").fillna("__MISSING__").astype(str)
    return x, xt, numeric, categorical


def make_candidates(numeric, categorical, threads, quick=False):
    """Preprocessing is fitted within each fold, never on validation or test."""
    def prep(linear):
        cat = (OneHotEncoder(handle_unknown="ignore", sparse_output=True)
               if linear else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True,
                                               keep_empty_features=True))]
        if linear:
            num_steps.append(("scale", StandardScaler()))
        return ColumnTransformer([("num", Pipeline(num_steps), numeric),
                                  ("cat", cat, categorical)],
                                 remainder="drop", sparse_threshold=0.3 if linear else 0.0)
    def model(est, linear=False):
        return Pipeline([("preprocess", prep(linear)), ("estimator", est)])
    n = 100 if quick else 500
    models = {
        "logistic": model(LogisticRegression(C=1.0, max_iter=1000, random_state=SEED), True),
        "xgb_depth6": model(XGBClassifier(n_estimators=n, max_depth=6, learning_rate=.05,
             subsample=.85, colsample_bytree=.85, reg_lambda=3, tree_method="hist",
             eval_metric="auc", random_state=SEED, n_jobs=threads)),
        "lgb_leaves31": model(LGBMClassifier(n_estimators=n, num_leaves=31, learning_rate=.05,
             subsample=.85, subsample_freq=1, colsample_bytree=.85, reg_lambda=3,
             random_state=SEED, n_jobs=threads, verbosity=-1)),
        "cat_depth6": model(CatBoostClassifier(iterations=n, depth=6, learning_rate=.05,
             l2_leaf_reg=5, loss_function="Logloss", random_seed=SEED, thread_count=threads,
             verbose=False, allow_writing_files=False)),
    }
    if not quick:
        models.update({
            "xgb_depth8": model(XGBClassifier(n_estimators=750, max_depth=8, learning_rate=.035,
                 subsample=.9, colsample_bytree=.9, reg_lambda=5, tree_method="hist",
                 eval_metric="auc", random_state=SEED, n_jobs=threads)),
            "lgb_leaves63": model(LGBMClassifier(n_estimators=750, num_leaves=63,
                 learning_rate=.035, min_child_samples=40, subsample=.9, subsample_freq=1,
                 colsample_bytree=.9, reg_lambda=5, random_state=SEED, n_jobs=threads, verbosity=-1)),
            "cat_depth8": model(CatBoostClassifier(iterations=750, depth=8, learning_rate=.035,
                 l2_leaf_reg=5, loss_function="Logloss", random_seed=SEED, thread_count=threads,
                 verbose=False, allow_writing_files=False)),
        })
    return models


def predict_prob(model, x):
    p = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid predicted probabilities.")
    return p


def eda(train, test, features, y, out):
    audit = pd.DataFrame({"feature": features,
                         "train_dtype": [str(train[c].dtype) for c in features],
                         "train_missing": [int(train[c].isna().sum()) for c in features],
                         "test_missing": [int(test[c].isna().sum()) for c in features],
                         "train_unique": [int(train[c].nunique()) for c in features]})
    audit.to_csv(out / "data_quality.csv", index=False)
    counts = y.value_counts().sort_index()
    summary = {"train_rows": len(train), "test_rows": len(test), "raw_features": len(features),
               "class_counts": {str(k): int(v) for k, v in counts.items()},
               "duplicate_feature_rows_train": int(train[features].duplicated().sum()),
               "duplicate_feature_rows_test": int(test[features].duplicated().sum())}
    (out / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Not satisfied (0)", "Satisfied (1)"], [counts.get(0, 0), counts.get(1, 0)],
           color=["#64748b", "#0891b2"])
    ax.set(title="Training target distribution", ylabel="Number of records")
    fig.tight_layout(); fig.savefig(out / "target_distribution.png", dpi=150); plt.close(fig)
    missing = audit.set_index("feature")[["train_missing", "test_missing"]].copy()
    missing["train_missing"] /= len(train)
    missing["test_missing"] /= len(test)
    missing = missing.loc[missing.max(axis=1).sort_values(ascending=False).head(15).index]
    fig, ax = plt.subplots(figsize=(9, 5))
    missing.iloc[::-1].plot.barh(ax=ax, color=["#0891b2", "#94a3b8"])
    ax.set(title="Missing data rates (top 15 features)", xlabel="Fraction of records")
    fig.tight_layout(); fig.savefig(out / "missing_data.png", dpi=150); plt.close(fig)
    nums = train[features].select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if len(nums.columns):
        corr = nums.corrwith(y).dropna().sort_values(key=abs).tail(15)
        if len(corr):
            fig, ax = plt.subplots(figsize=(9, 5))
            corr.plot.barh(ax=ax, color=["#64748b" if v < 0 else "#0891b2" for v in corr])
            ax.set(title="Numeric-feature correlation with satisfaction", xlabel="Pearson correlation")
            fig.tight_layout(); fig.savefig(out / "numeric_correlation.png", dpi=150); plt.close(fig)
    return summary


def validate_submission(sample, test, predictions):
    if len(predictions) != len(test) or not np.isfinite(predictions).all():
        raise ValueError("Invalid test prediction array.")
    lookup = pd.Series(predictions, index=test[ID])
    submit = sample[[ID]].copy()
    submit[TARGET] = submit[ID].map(lookup)
    if (submit[TARGET].isna().any() or not submit[TARGET].between(0, 1).all()
            or not submit[ID].equals(sample[ID])):
        raise ValueError("Submission format/ID/probability check failed.")
    return submit


def run(data_dir: Path, out: Path, folds=3, threads=8, quick=False):
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    train, test, sample, features = load_data(data_dir)
    y = parse_target(train[TARGET]).reset_index(drop=True)
    summary = eda(train, test, features, y, out)
    x = feature_engineering(train[features])
    xt = feature_engineering(test[features])
    if list(x.columns) != list(xt.columns):
        raise ValueError("Engineered feature schema mismatch.")
    x, xt, numeric, categorical = align_types(x, xt)
    # Holdout remains untouched until model and ensemble are selected on development folds.
    dev, hold = train_test_split(np.arange(len(y)), test_size=.15, stratify=y, random_state=SEED)
    yd = y.iloc[dev].reset_index(drop=True)
    xd = x.iloc[dev].reset_index(drop=True)
    if yd.value_counts().min() < folds:
        raise ValueError("Not enough minority examples for requested folds.")
    split = list(StratifiedKFold(folds, shuffle=True, random_state=SEED).split(xd, yd))
    candidates = make_candidates(numeric, categorical, threads, quick)
    oof, scores = {}, []
    for name, template in candidates.items():
        pred = np.zeros(len(yd), dtype=float)
        fold_auc = []
        print(f"Training {name}", flush=True)
        for i, (a, b) in enumerate(split, 1):
            fitted = clone(template).fit(xd.iloc[a], yd.iloc[a])
            pred[b] = predict_prob(fitted, xd.iloc[b])
            auc = roc_auc_score(yd.iloc[b], pred[b])
            fold_auc.append(auc)
            print(f"  fold {i}: {auc:.6f}", flush=True)
        oof[name] = pred
        scores.append({"model": name, "mean_fold_auc": float(np.mean(fold_auc)),
                       "std_fold_auc": float(np.std(fold_auc)), "oof_auc": roc_auc_score(yd, pred),
                       **{f"fold_{i+1}_auc": v for i, v in enumerate(fold_auc)}})
    comparison = pd.DataFrame(scores).sort_values("oof_auc", ascending=False)
    ranked = comparison["model"].tolist()
    best = [ranked[0]]
    best_auc = float(comparison.iloc[0]["oof_auc"])
    blends = []
    for k in range(2, min(3, len(ranked)) + 1):
        members = ranked[:k]
        p = np.mean([oof[n] for n in members], axis=0)
        auc = float(roc_auc_score(yd, p))
        blends.append({"members": members, "oof_auc": auc})
        if auc > best_auc:
            best, best_auc = members, auc
    comparison.to_csv(out / "model_comparison.csv", index=False)
    pd.DataFrame({"id": train.iloc[dev][ID].to_numpy(), TARGET: yd, **oof}).to_csv(
        out / "development_oof_predictions.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    comparison.iloc[::-1].plot.barh(x="model", y="oof_auc", ax=ax, legend=False,
                                    color="#0891b2", xlim=(0, 1))
    ax.set(title="Development out-of-fold ROC-AUC", xlabel="ROC-AUC", ylabel="")
    fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=150); plt.close(fig)
    print(f"Selected: {best} (development OOF AUC {best_auc:.6f})", flush=True)
    fitted_dev = [clone(candidates[name]).fit(x.iloc[dev], y.iloc[dev]) for name in best]
    ph = np.mean([predict_prob(m, x.iloc[hold]) for m in fitted_dev], axis=0)
    yh = y.iloc[hold]
    label = (ph >= .5).astype(int)
    metrics = {"roc_auc": float(roc_auc_score(yh, ph)),
               "average_precision": float(average_precision_score(yh, ph)),
               "log_loss": float(log_loss(yh, ph)),
               "accuracy_at_0_5": float(accuracy_score(yh, label)),
               "balanced_accuracy_at_0_5": float(balanced_accuracy_score(yh, label)),
               "confusion_matrix_at_0_5": confusion_matrix(yh, label, labels=[0, 1]).tolist()}
    fpr, tpr, _ = roc_curve(yh, ph)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"Selected model AUC = {metrics['roc_auc']:.4f}", color="#0891b2")
    ax.plot([0, 1], [0, 1], "--", color="#888888", label="Random ranking")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Untouched holdout ROC")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out / "holdout_roc.png", dpi=150); plt.close(fig)
    pd.DataFrame({ID: train.iloc[hold][ID].to_numpy(), TARGET: yh.to_numpy(),
                  "probability": ph}).to_csv(out / "holdout_predictions.csv", index=False)
    del fitted_dev
    # Refit chosen model(s) on all labeled records for competition predictions.
    final_models = []
    for name in best:
        print(f"Full-data refit: {name}", flush=True)
        final_models.append(clone(candidates[name]).fit(x, y))
    ptest = np.mean([predict_prob(m, xt) for m in final_models], axis=0)
    submission = validate_submission(sample, test, ptest)
    submission.to_csv(out / "submission.csv", index=False)
    joblib.dump({"models": final_models, "names": best, "raw_features": features,
                 "engineered_features": list(x.columns), "numeric": numeric,
                 "categorical": categorical, "positive_class": 1}, out / "trained_model.joblib")
    report = {**summary, "engineered_feature_count": len(x.columns), "quick_mode": quick,
              "seed": SEED, "folds": folds, "development_rows": len(dev), "holdout_rows": len(hold),
              "selected_models": best, "selected_development_oof_auc": best_auc,
              "ensemble_trials": blends, "holdout_metrics": metrics, "submission_rows": len(submission),
              "elapsed_seconds": round(time.time() - started, 2)}
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "RESULTS.md").write_text(
        "# Airline Satisfaction — Training Results\n\n"
        f"- Training records: {len(train):,}\n- Test records: {len(test):,}\n"
        f"- Development CV: {folds} stratified folds; 15% untouched holdout.\n"
        f"- Selected model(s): {', '.join(best)}\n"
        f"- Development OOF ROC-AUC: {best_auc:.6f}\n"
        f"- Untouched holdout ROC-AUC: {metrics['roc_auc']:.6f}\n"
        f"- Holdout log loss: {metrics['log_loss']:.6f}\n"
        f"- Submission validated: {len(submission):,} probabilities in sample ID order.\n\n"
        "These are local validation results, not a Kaggle leaderboard score. "
        "Model selection and blending were based only on development out-of-fold predictions. "
        "The final models were refit on all labeled records. "
        "Synthetic competition data may not generalize to real passenger populations.\n",
        encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--quick", action="store_true", help="One candidate per model family; fewer trees.")
    args = parser.parse_args()
    if args.folds < 2 or args.threads < 1:
        parser.error("folds must be >=2 and threads >=1")
    run(args.data, args.out, args.folds, args.threads, args.quick)


if __name__ == "__main__":
    main()
