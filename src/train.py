"""
train.py
--------
Trains and compares two models for predicting claim denial:

  1. Logistic Regression  (interpretable baseline)
  2. XGBoost              (main model -- handles nonlinearities/interactions)

Model selection is driven by the business constraint stated in the prompt:
reviewers can only look at the TOP 25% highest-risk claims. So instead of
picking the model with the best plain accuracy or even the best ROC-AUC, we
pick the model with the best "denial capture rate at top 25%" on the
VALIDATION split -- i.e. of all claims that will actually be denied, what
fraction show up in the top quartile of predicted risk?

Usage:
    python src/train.py --data_path data/claims_history.csv --model xgboost --seed 42
    python src/train.py --data_path data/claims_history.csv --model both --seed 42
"""

from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data_preprocessing import (
    build_preprocessor,
    get_feature_columns,
    load_history,
    split_history,
)
from evaluate import capture_rate_at_k, evaluate_predictions

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def build_model(name: str, seed: int):
    if name == "logreg":
        return LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed
        )
    if name == "xgboost":
        # Kept shallow and regularized on purpose: ~2,100 training rows is a
        # small dataset, and a deeper/less-regularized model overfit train
        # and underperformed logreg on validation during tuning.
        return XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            min_child_weight=5,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=4,
        )
    raise ValueError(f"Unknown model: {name}")


def make_pipeline(model_name: str, seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", build_model(model_name, seed)),
        ]
    )


def train_one(model_name: str, train_df, val_df, feature_cols, seed: int):
    X_train, y_train = train_df[feature_cols], train_df["is_denied"]
    X_val, y_val = val_df[feature_cols], val_df["is_denied"]

    pipe = make_pipeline(model_name, seed)
    pipe.fit(X_train, y_train)

    val_scores = pipe.predict_proba(X_val)[:, 1]
    metrics = evaluate_predictions(y_val.values, val_scores)
    return pipe, metrics


def main():
    parser = argparse.ArgumentParser(description="Train claim-denial classifier")
    parser.add_argument("--data_path", default="data/claims_history.csv")
    parser.add_argument(
        "--model", choices=["logreg", "xgboost", "both"], default="both"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_history(args.data_path)
    train_df, val_df, test_df = split_history(df)
    feature_cols = get_feature_columns()

    candidates = ["logreg", "xgboost"] if args.model == "both" else [args.model]

    results = {}
    pipes = {}
    for name in candidates:
        pipe, metrics = train_one(name, train_df, val_df, feature_cols, args.seed)
        results[name] = metrics
        pipes[name] = pipe
        print(f"\n[{name}] validation metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Model selection: highest denial capture rate at top 25% on validation.
    best_name = max(results, key=lambda n: results[n]["capture_rate_at_25pct"])
    best_pipe = pipes[best_name]
    print(f"\nSelected model: {best_name} "
          f"(capture_rate_at_25pct={results[best_name]['capture_rate_at_25pct']:.4f})")

    # Refit best model on train+validation before final test evaluation,
    # so the test set (held out completely so far) reflects real deployment.
    import pandas as pd
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    final_pipe = make_pipeline(best_name, args.seed)
    final_pipe.fit(trainval_df[feature_cols], trainval_df["is_denied"])

    test_scores = final_pipe.predict_proba(test_df[feature_cols])[:, 1]
    test_metrics = evaluate_predictions(test_df["is_denied"].values, test_scores)
    print(f"\n[{best_name}] TEST metrics (final model, trained on train+validation):")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    model_path = os.path.join(args.output_dir, "model.pkl")
    joblib.dump({"pipeline": final_pipe, "model_name": best_name,
                 "feature_cols": feature_cols}, model_path)
    print(f"\nSaved final model to {model_path}")

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "validation_metrics": results,
                "selected_model": best_name,
                "test_metrics": test_metrics,
            },
            f,
            indent=2,
        )
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
