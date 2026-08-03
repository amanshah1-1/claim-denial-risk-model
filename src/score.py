"""
score.py
--------
Scores current_claims.csv with the trained model and writes
predictions_current_claims.csv, sorted highest-risk first.

For each claim we also report the top 2-3 "risk factors" -- the features
that pushed that specific claim's score up the most. For the XGBoost model
this uses SHAP values (per-claim, per-feature attribution). This is what
feeds both the `top_risk_factors` column and the grounding facts handed to
the LLM explanation step in explain.py.

Usage:
    python src/score.py --model_path outputs/model.pkl \
        --data_path data/current_claims.csv \
        --output_path outputs/predictions_current_claims.csv
"""

from __future__ import annotations

import argparse
import os

import joblib
import numpy as np
import pandas as pd

from data_preprocessing import load_current

# Human-readable labels for engineered / raw features, used in top_risk_factors
# and passed to the LLM prompt so explanations don't contain column-name jargon.
FEATURE_LABELS = {
    "auth_gap": "prior authorization required but not on file",
    "referral_gap": "referral required but not on file",
    "underdocumented": "missing documentation or unverified eligibility",
    "missing_documentation_flag": "required documentation appears to be missing",
    "eligibility_verified": "patient eligibility was not verified beforehand",
    "is_in_network": "provider is out-of-network for this payer",
    "late_submission": "claim submitted more than 30 days after service",
    "days_to_submit": "long delay between service date and claim submission",
    "payment_ratio": "expected payment is unusually low relative to billed amount",
    "prior_auth_required": "this service requires prior authorization",
    "has_prior_auth": "prior authorization is not on file",
    "referral_required": "this service requires a referral",
    "referral_present": "referral is not on file",
    "total_billed": "high total billed amount",
    "expected_payment": "expected payment amount",
    "num_procedures": "number of procedure codes on the claim",
    "num_diagnoses": "number of diagnosis codes on the claim",
    "payer_type": "payer type",
    "payer_id": "specific payer",
    "visit_type": "visit type",
}


def label_for(raw_feature_name: str) -> str:
    """Map a one-hot/transformed feature name like 'cat__payer_type_BCBS'
    or 'num__auth_gap' back to a plain-English label."""
    name = raw_feature_name.split("__", 1)[-1]
    # one-hot columns look like 'payer_type_BCBS' -> base col is 'payer_type'
    for base_col, label in FEATURE_LABELS.items():
        if name == base_col:
            return label
    for base_col, label in FEATURE_LABELS.items():
        if name.startswith(base_col + "_"):
            value = name[len(base_col) + 1:]
            return f"{base_col.replace('_', ' ')} = {value}"
    return name.replace("_", " ")


def compute_shap_top_factors(pipeline, X_raw: pd.DataFrame, top_n: int = 3):
    """Returns a list (one per row) of the top_n contributing feature labels,
    ranked by SHAP value (only positive/risk-increasing contributions)."""
    import shap

    model = pipeline.named_steps["model"]
    preprocess = pipeline.named_steps["preprocess"]
    X_transformed = preprocess.transform(X_raw)
    feature_names = preprocess.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        # Linear model fallback: contribution = coef * standardized value
        coefs = model.coef_[0]
        shap_values = X_transformed * coefs

    # Contributions below this (in log-odds space) are noise -- e.g. a
    # one-hot category the model has barely learned anything about -- and
    # would be misleading to present to an analyst as "the reason" a claim
    # is risky.
    MIN_SHAP_MAGNITUDE = 0.05

    top_factors_per_row = []
    for row in shap_values:
        order = np.argsort(-row)[:top_n]
        # Only keep factors that meaningfully push risk UP
        labels = [
            label_for(feature_names[i]) for i in order
            if row[i] > MIN_SHAP_MAGNITUDE
        ]
        if not labels:
            labels = ["no strong individual risk driver -- score reflects a mix of small factors"]
        top_factors_per_row.append(labels)
    return top_factors_per_row


def assign_risk_tier(scores: np.ndarray) -> np.ndarray:
    """High = top 25% by score, Medium = next 25% (25-50th pctile from top),
    Low = bottom 50%. Thresholds are computed on the scored population itself
    (current_claims.csv) since that is the population the review team
    actually has to triage; see README for the rationale."""
    high_cut = np.percentile(scores, 75)
    med_cut = np.percentile(scores, 50)
    tiers = np.where(scores >= high_cut, "High",
             np.where(scores >= med_cut, "Medium", "Low"))
    return tiers


def main():
    parser = argparse.ArgumentParser(description="Score current claims for denial risk")
    parser.add_argument("--model_path", default="outputs/model.pkl")
    parser.add_argument("--data_path", default="data/current_claims.csv")
    parser.add_argument("--output_path", default="outputs/predictions_current_claims.csv")
    parser.add_argument("--threshold", type=float, default=None,
                         help="Probability threshold for predicted_denial=1. "
                              "Defaults to the top-25%% cutoff on this file.")
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    pipeline, feature_cols = bundle["pipeline"], bundle["feature_cols"]

    df = load_current(args.data_path)
    X = df[feature_cols]

    scores = pipeline.predict_proba(X)[:, 1]
    df["denial_probability"] = scores

    threshold = args.threshold if args.threshold is not None else np.percentile(scores, 75)
    df["predicted_denial"] = (scores >= threshold).astype(int)
    df["risk_tier"] = assign_risk_tier(scores)

    top_factors = compute_shap_top_factors(pipeline, X, top_n=3)
    df["top_risk_factors"] = ["; ".join(f) for f in top_factors]

    df["explanation"] = ""  # filled in by explain.py for the top 10

    df_sorted = df.sort_values("denial_probability", ascending=False).reset_index(drop=True)

    out_cols = [
        "claim_id", "denial_probability", "predicted_denial", "risk_tier",
        "top_risk_factors", "explanation",
    ]
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    df_sorted[out_cols].to_csv(args.output_path, index=False)
    print(f"Scored {len(df_sorted)} claims. Threshold used: {threshold:.4f}")
    print(f"Risk tier counts:\n{df_sorted['risk_tier'].value_counts()}")
    print(f"Saved to {args.output_path}")


if __name__ == "__main__":
    main()
