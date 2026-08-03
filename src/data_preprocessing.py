"""
data_preprocessing.py
----------------------
Loads raw claim CSVs and turns them into a modeling-ready feature matrix.

Design notes
------------
- All feature engineering lives here so train.py, evaluate.py, and score.py
  build features identically (no train/serve skew).
- claim_id, split, is_denied, denial_reason are never used as model inputs.
- Categorical columns are one-hot encoded; the encoder is fit on TRAIN only
  and reused (via the returned ColumnTransformer) for validation/test/current.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_NUMERIC_COLS = [
    "total_billed",
    "expected_payment",
    "num_procedures",
    "num_diagnoses",
    "days_to_submit",
]

RAW_BINARY_COLS = [
    "prior_auth_required",
    "has_prior_auth",
    "is_in_network",
    "missing_documentation_flag",
    "eligibility_verified",
    "referral_required",
    "referral_present",
]

CATEGORICAL_COLS = ["payer_id", "payer_type", "visit_type"]

# Engineered features that encode "the gap between what's required and what's
# on file" -- these are the fields a front-end reviewer actually thinks about,
# and they matter more than the raw flags alone.
ENGINEERED_NUMERIC_COLS = [
    "payment_ratio",
    "auth_gap",
    "referral_gap",
    "underdocumented",
    "late_submission",
]

ID_COLS = ["claim_id"]
NON_FEATURE_COLS = ["split", "is_denied", "denial_reason", "service_month"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns. Pure function -- safe to call on any of the
    three files (history-train/val/test, or current_claims)."""
    df = df.copy()

    # Avoid divide-by-zero; a $0 billed claim is degenerate anyway.
    df["payment_ratio"] = df["expected_payment"] / df["total_billed"].replace(0, pd.NA)
    df["payment_ratio"] = df["payment_ratio"].fillna(df["payment_ratio"].median())

    # "Gap" features: requirement is present but proof-of-compliance is not.
    df["auth_gap"] = (
        (df["prior_auth_required"] == 1) & (df["has_prior_auth"] == 0)
    ).astype(int)
    df["referral_gap"] = (
        (df["referral_required"] == 1) & (df["referral_present"] == 0)
    ).astype(int)
    df["underdocumented"] = (
        (df["missing_documentation_flag"] == 1) | (df["eligibility_verified"] == 0)
    ).astype(int)

    # Timely-filing risk: most payers cut off around 30-90 days; flag long tails.
    df["late_submission"] = (df["days_to_submit"] > 30).astype(int)

    return df


def get_feature_columns() -> list[str]:
    return RAW_NUMERIC_COLS + RAW_BINARY_COLS + ENGINEERED_NUMERIC_COLS + CATEGORICAL_COLS


def load_history(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return engineer_features(df)


def load_current(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return engineer_features(df)


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: scale numeric/binary/engineered, one-hot the
    categoricals. Fit only on the training split; reuse everywhere else."""
    numeric_cols = RAW_NUMERIC_COLS + RAW_BINARY_COLS + ENGINEERED_NUMERIC_COLS
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ]
    )


def split_history(df: pd.DataFrame):
    """Return (train, validation, test) using the provided split column."""
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "validation"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return train, val, test


def get_feature_names_out(preprocessor: ColumnTransformer) -> list[str]:
    """Human-readable names for the transformed feature matrix, used later
    for feature-importance / top-risk-factor reporting."""
    return list(preprocessor.get_feature_names_out())
