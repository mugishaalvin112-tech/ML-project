"""Model training module.

Trains and compares machine learning classification models to predict
student performance (Pass/Fail).

Models compared:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Each model is wrapped in a scikit-learn Pipeline so that preprocessing
(scaling where helpful) and the estimator are applied together, preventing
data leakage and ensuring consistent inference.
"""

from __future__ import annotations

import os
from typing import Optional

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Fixed random state for reproducibility across all models.
RANDOM_STATE: int = 42

# Model registry: name -> untrained pipeline.
MODEL_PIPELINES: dict = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
    ]),
    "Decision Tree": Pipeline([
        ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE)),
    ]),
}


def train_all_models(X_train: np.ndarray,
                     y_train: np.ndarray) -> dict:
    """Train all registered classification models on the training data.

    Only the training data is used for fitting; the testing data is held out
    for evaluation to avoid data leakage.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        A dictionary mapping model name to the fitted pipeline.
    """
    trained_models: dict = {}
    for name, pipeline in MODEL_PIPELINES.items():
        fitted = pipeline.fit(X_train, y_train)
        trained_models[name] = fitted
    return trained_models


def train_best_model(X_train: np.ndarray,
                     y_train: np.ndarray,
                     model_name: str = "Random Forest") -> Pipeline:
    """Train a single specified model.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        model_name: Name of the model to train (must exist in MODEL_PIPELINES).

    Returns:
        The fitted pipeline.

    Raises:
        ValueError: If ``model_name`` is not a registered model.
    """
    if model_name not in MODEL_PIPELINES:
        available = ", ".join(MODEL_PIPELINES.keys())
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {available}"
        )
    pipeline = MODEL_PIPELINES[model_name]
    return pipeline.fit(X_train, y_train)


def get_available_models() -> list[str]:
    """Return the list of available model names."""
    return list(MODEL_PIPELINES.keys())


def predict_with_model(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Generate class predictions using a fitted model.

    Args:
        model: A fitted scikit-learn pipeline.
        X: Feature matrix to predict on.

    Returns:
        Array of predicted class labels (0/1).
    """
    return model.predict(X)


def predict_proba_with_model(model: Pipeline, X: np.ndarray) -> Optional[np.ndarray]:
    """Generate class probabilities using a fitted model, where supported.

    Args:
        model: A fitted scikit-learn pipeline.
        X: Feature matrix to predict on.

    Returns:
        Array of predicted class probabilities, or None if the model does not
        support probability prediction.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return None


def save_model(model: Pipeline, path: str) -> str:
    """Save a fitted model pipeline to disk using joblib.

    Args:
        model: A fitted scikit-learn pipeline.
        path: Destination file path (e.g. 'models/best_model.pkl').

    Returns:
        Absolute path to the saved model file.
    """
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    joblib.dump(model, abs_path)
    return abs_path


def load_model(path: str) -> Pipeline:
    """Load a fitted model pipeline from disk.

    Args:
        path: Path to the saved model file.

    Returns:
        The loaded scikit-learn pipeline.
    """
    return joblib.load(path)
