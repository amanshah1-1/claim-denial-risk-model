"""
evaluate.py
-----------
Metrics and plots for the claim-denial classifier.

The headline metric is "denial capture rate at top K%": if the review team
can only look at the top 25% of claims by risk score, what fraction of the
claims that actually get denied are sitting in that top 25%? This is the
number a non-technical manager cares about, and it is what train.py uses for
model selection and threshold-setting.

Usage:
    python src/evaluate.py --model_path outputs/model.pkl --data_path data/claims_history.csv
"""

from __future__ import annotations

import argparse
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from data_preprocessing import load_history, split_history

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")


def capture_rate_at_k(y_true: np.ndarray, y_score: np.ndarray, k_pct: float = 0.25):
    """Of all true positives, what fraction fall in the top k_pct of scores?
    Also returns precision within that top slice."""
    n = len(y_score)
    k = max(1, int(np.ceil(n * k_pct)))
    order = np.argsort(-y_score)
    top_idx = order[:k]

    total_positives = y_true.sum()
    positives_in_top = y_true[top_idx].sum()

    capture_rate = positives_in_top / total_positives if total_positives > 0 else 0.0
    precision_at_k = positives_in_top / k if k > 0 else 0.0
    return capture_rate, precision_at_k, k


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    capture_25, precision_25, k25 = capture_rate_at_k(y_true, y_score, 0.25)

    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "capture_rate_at_25pct": float(capture_25),
        "precision_at_25pct": float(precision_25),
        "n_reviewed_at_25pct": int(k25),
        "base_rate": float(y_true.mean()),
    }
    return metrics


def plot_pr_curve(y_true, y_score, out_path):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    plt.figure(figsize=(5, 4))
    plt.plot(recall, precision, color="#2b6cb0")
    plt.xlabel("Recall (denial capture rate)")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Test Set)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_score, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color="#c05621")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test Set)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_capture_curve(y_true, y_score, out_path):
    """Capture rate as a function of review-list size, 5%-100%."""
    pcts = np.arange(0.05, 1.01, 0.05)
    rates = [capture_rate_at_k(y_true, y_score, p)[0] for p in pcts]
    plt.figure(figsize=(5, 4))
    plt.plot(pcts * 100, rates, marker="o", color="#276749")
    plt.axvline(25, linestyle="--", color="gray", label="Review capacity (25%)")
    plt.xlabel("% of claims reviewed (highest risk first)")
    plt.ylabel("% of denials captured")
    plt.title("Denial Capture Rate vs. Review Capacity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_score_distribution(y_true, y_score, out_path):
    plt.figure(figsize=(5, 4))
    plt.hist(y_score[y_true == 0], bins=30, alpha=0.6, label="Not denied", color="#4299e1")
    plt.hist(y_score[y_true == 1], bins=30, alpha=0.6, label="Denied", color="#e53e3e")
    plt.xlabel("Predicted denial probability")
    plt.ylabel("Number of claims")
    plt.title("Predicted Risk Score Distribution by Outcome")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_importance(pipeline, out_path, top_n=15):
    """Works for tree models (feature_importances_) and linear models (coef_)."""
    model = pipeline.named_steps["model"]
    preprocess = pipeline.named_steps["preprocess"]
    feature_names = preprocess.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = "XGBoost Feature Importance (gain-based)"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
        title = "Logistic Regression |Coefficient|"
    else:
        return

    order = np.argsort(importances)[-top_n:]
    plt.figure(figsize=(6, 5))
    plt.barh(range(len(order)), importances[order], color="#5a67d8")
    plt.yticks(range(len(order)), [feature_names[i] for i in order])
    plt.xlabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained claim-denial model")
    parser.add_argument("--model_path", default="outputs/model.pkl")
    parser.add_argument("--data_path", default="data/claims_history.csv")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--fig_dir", default=FIG_DIR)
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)

    bundle = joblib.load(args.model_path)
    pipeline, feature_cols = bundle["pipeline"], bundle["feature_cols"]

    df = load_history(args.data_path)
    train_df, val_df, test_df = split_history(df)
    eval_df = {"train": train_df, "validation": val_df, "test": test_df}[args.split]

    X = eval_df[feature_cols]
    y = eval_df["is_denied"].values
    scores = pipeline.predict_proba(X)[:, 1]

    metrics = evaluate_predictions(y, scores)
    print(f"Metrics on {args.split} split:")
    print(json.dumps(metrics, indent=2))

    plot_pr_curve(y, scores, os.path.join(args.fig_dir, f"pr_curve_{args.split}.png"))
    plot_roc_curve(y, scores, os.path.join(args.fig_dir, f"roc_curve_{args.split}.png"))
    plot_capture_curve(y, scores, os.path.join(args.fig_dir, f"capture_curve_{args.split}.png"))
    plot_score_distribution(y, scores, os.path.join(args.fig_dir, f"score_dist_{args.split}.png"))
    plot_feature_importance(pipeline, os.path.join(args.fig_dir, "feature_importance.png"))
    print(f"Saved figures to {args.fig_dir}")


if __name__ == "__main__":
    main()
