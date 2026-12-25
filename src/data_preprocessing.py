"""Data preprocessing module.

Handles loading, cleaning, transformation, and preparation of student data
before model training.

The target variable is ``performance`` (Pass/Fail). ``final_score`` is
excluded from the model feature matrix because it directly determines the
target label, which would cause data leakage.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Feature columns used for modeling (final_score intentionally excluded to
# avoid data leakage).
FEATURE_COLUMNS: list[str] = [
    "study_hours",
    "attendance_rate",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
    "internet_access",
]

TARGET_COLUMN: str = "performance"

# Categorical columns that need encoding.
CATEGORICAL_COLUMNS: list[str] = ["internet_access"]

# Numerical columns.
NUMERICAL_COLUMNS: list[str] = [
    "study_hours",
    "attendance_rate",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
]


def load_dataset(path: str) -> pd.DataFrame:
    """Load a student dataset from a CSV file.

    Args:
        path: Path to the CSV file.

    Returns:
        Loaded pandas DataFrame.
    """
    df = pd.read_csv(path)
    return df


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print basic dataset inspection information.

    Displays first/last records, dimensions, data types, descriptive
    statistics, missing values, and duplicates.

    Args:
        df: Input pandas DataFrame.
    """
    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)

    print("\nFirst five records:")
    print(df.head())

    print("\nLast five records:")
    print(df.tail())

    print("\nDataset dimensions (rows, columns):")
    print(df.shape)

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nDescriptive statistics:")
    print(df.describe(include="all"))

    print("\nMissing values per column:")
    print(df.isnull().sum())
    print(f"Total missing values: {int(df.isnull().sum().sum())}")

    print("\nNumber of duplicate records:")
    print(int(df.duplicated().sum()))

    print("\nTarget value distribution:")
    print(df[TARGET_COLUMN].value_counts())


def identify_column_types(df: pd.DataFrame) -> Tuple[list[str], list[str]]:
    """Identify categorical and numerical columns.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A tuple of (categorical_columns, numerical_columns).
    """
    categorical = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    numerical = [c for c in NUMERICAL_COLUMNS if c in df.columns]
    return categorical, numerical


def encode_categorical(df: pd.DataFrame,
                       fit_encoder: bool = True,
                       encoder: Optional[LabelEncoder] = None) -> Tuple[pd.DataFrame, LabelEncoder]:
    """Encode categorical variables using label encoding.

    ``internet_access`` (Yes/No) is encoded to 1/0.

    Args:
        df: Input pandas DataFrame.
        fit_encoder: Whether to fit a new encoder (True) or reuse an
            existing one (False, for consistent inference encoding).
        encoder: Existing LabelEncoder to reuse when fit_encoder is False.

    Returns:
        A tuple of (encoded DataFrame, LabelEncoder).
    """
    df = df.copy()

    if fit_encoder or encoder is None:
        encoder = LabelEncoder()

    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            if fit_encoder:
                df[col] = encoder.fit_transform(df[col].astype(str))
            else:
                df[col] = encoder.transform(df[col].astype(str))

    return df, encoder


def prepare_features_target(df: pd.DataFrame,
                            encoder: Optional[LabelEncoder] = None,
                            fit_encoder: bool = True) -> Tuple[np.ndarray, np.ndarray, LabelEncoder, list[str]]:
    """Prepare the feature matrix X and target vector y.

    Categorical variables are encoded. ``final_score`` is excluded from X to
    prevent data leakage. The target ``performance`` is encoded to numeric
    labels (Fail=0, Pass=1) via LabelEncoder.

    Args:
        df: Input pandas DataFrame.
        encoder: Existing LabelEncoder for categorical features (inference).
        fit_encoder: Whether to fit a new encoder (training) or reuse.

    Returns:
        A tuple of (X, y, feature_encoder, feature_names) where X is the
        feature matrix, y is the target vector, feature_encoder is the fitted
        LabelEncoder for categorical features, and feature_names is the list
        of feature column names.
    """
    df = df.copy()

    # Encode categorical features.
    df, feature_encoder = encode_categorical(
        df, fit_encoder=fit_encoder, encoder=encoder
    )

    # Feature matrix: exclude final_score (data leakage) and the target.
    X = df[FEATURE_COLUMNS].values

    # Target vector: encode Pass/Fail to 1/0.
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[TARGET_COLUMN].values.astype(str))

    feature_names = list(FEATURE_COLUMNS)

    return X, y, feature_encoder, feature_names, target_encoder


def split_dataset(X: np.ndarray,
                  y: np.ndarray,
                  test_size: float = 0.2,
                  random_state: int = 42,
                  stratify: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split the dataset into training and testing sets.

    Uses stratified splitting when possible so that both sets preserve the
    class distribution of the target variable.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Proportion of data to reserve for testing.
        random_state: Seed for reproducibility.
        stratify: Whether to use stratified splitting.

    Returns:
        A tuple of (X_train, X_test, y_train, y_test).
    """
    stratify_arg = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(csv_path: str,
                        test_size: float = 0.2,
                        random_state: int = 42) -> dict:
    """End-to-end preprocessing: load, inspect, encode, split.

    Args:
        csv_path: Path to the raw CSV dataset.
        test_size: Proportion of data reserved for testing.
        random_state: Seed for reproducibility.

    Returns:
        A dictionary containing X_train, X_test, y_train, y_test, the fitted
        feature encoder, the target encoder, feature names, and the raw
        DataFrame.
    """
    df = load_dataset(csv_path)
    inspect_dataset(df)

    X, y, feature_encoder, feature_names, target_encoder = prepare_features_target(
        df, fit_encoder=True
    )

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=test_size, random_state=random_state, stratify=True
    )

    return {
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_encoder": feature_encoder,
        "target_encoder": target_encoder,
        "feature_names": feature_names,
        "X": X,
        "y": y,
    }
