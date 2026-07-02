"""
data_preprocessing.py
----------------------
Handles all data cleaning, feature engineering and encoding logic so that
the exact same transformations can be reused at training time and at
prediction time (this avoids the classic "training/serving skew" bug).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

CATEGORICAL_COLS = [
    "Department",
    "JobRole",
    "Gender",
    "MaritalStatus",
    "EducationField",
    "OverTime",
    "BusinessTravel",
]

DROP_COLS = ["EmployeeID"]

TARGET_COL = "Attrition"


def load_data(path):
    """Load raw CSV data."""
    df = pd.read_csv(path)
    return df


def engineer_features(df):
    """Create a few extra, business-meaningful features."""
    df = df.copy()

    # Tenure ratio: how much of total working life spent at current company
    df["TenureRatio"] = df["YearsAtCompany"] / df["TotalWorkingYears"].replace(0, 1)

    # Income per year of experience (proxy for being under/over paid)
    df["IncomePerYearExp"] = df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1)

    # Average satisfaction score across all satisfaction-type columns
    satisfaction_cols = [
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
    ]
    df["AvgSatisfaction"] = df[satisfaction_cols].mean(axis=1)

    # Promotion stagnation flag
    df["PromotionStagnation"] = (df["YearsSinceLastPromotion"] >= 4).astype(int)

    # Job hopping tendency
    df["JobHoppingRate"] = df["NumCompaniesWorked"] / (df["TotalWorkingYears"] + 1)

    return df


def clean_data(df):
    """Basic cleaning: drop irrelevant identifiers, handle any missing values."""
    df = df.copy()
    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Numeric columns: fill missing with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Categorical columns: fill missing with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_features(df, encoders=None, fit=True):
    """Label-encode categorical columns. Reuses fitted encoders at inference time."""
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # handle unseen categories gracefully
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    return df, encoders


def encode_target(df):
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
    return df


def full_preprocess_pipeline(path):
    """Convenience function used by train_model.py to go from raw CSV -> model-ready arrays."""
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_target(df)

    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    X, encoders = encode_features(X, fit=True)

    feature_columns = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)

    return X_scaled, y, encoders, scaler, feature_columns


def preprocess_single_record(record_dict, encoders, scaler, feature_columns):
    """
    Preprocess a single new employee (as a dict coming from the Flask form / API)
    using the SAME encoders + scaler that were fit during training.
    """
    df = pd.DataFrame([record_dict])
    df = clean_data(df) if TARGET_COL not in df.columns else clean_data(df.drop(columns=[TARGET_COL]))

    # Coerce any numeric-looking values (e.g. strings coming from a JSON API call
    # or an HTML form) into proper numeric dtypes before feature engineering.
    for col in df.columns:
        if col not in CATEGORICAL_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = engineer_features(df)
    df, _ = encode_features(df, encoders=encoders, fit=False)

    # Ensure column order matches training-time order; fill any missing engineered
    # columns with 0 just in case.
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    X_scaled = scaler.transform(df)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)
    return X_scaled
