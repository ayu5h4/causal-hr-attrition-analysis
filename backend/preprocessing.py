"""
preprocessing.py
================
Data loading and preprocessing for the HR Causal Attrition Analysis.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_data(filepath: str = "dataset/HR-Employee-Attrition.csv") -> pd.DataFrame:
    """Load the raw HR employee attrition dataset."""
    df = pd.read_csv(filepath)
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Perform full preprocessing pipeline:
    - Drop constant / ID columns
    - Encode Attrition as binary
    - Label-encode remaining categoricals
    - Return processed DataFrame + column metadata
    """
    df = df.copy()

    # Drop columns that add no information
    drop_cols = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Binary encode target
    df["Attrition"] = (df["Attrition"] == "Yes").astype(int)

    # Identify categorical columns (excluding target)
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    le = LabelEncoder()
    encoders = {}
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Numeric columns (excluding Attrition)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "Attrition"]

    return df, num_cols, cat_cols, encoders


def get_feature_target(df: pd.DataFrame, target: str = "Attrition"):
    """Split features and target."""
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def get_summary_stats(df: pd.DataFrame) -> dict:
    """Return summary statistics as a dict of DataFrames for display."""
    stats = {
        "shape": df.shape,
        "attrition_counts": df["Attrition"].value_counts().to_dict(),
        "attrition_rate": round(df["Attrition"].mean() * 100, 2),
        "describe": df.describe(),
    }
    return stats
