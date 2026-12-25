"""Prediction module.

Provides a working prediction interface for the Student Performance
Prediction System. A user supplies academic and attendance information and
the system returns a predicted performance (Pass/Fail) together with a
confidence estimate where supported.

The prediction module uses exactly the same features and preprocessing as
model training. ``final_score`` is NOT used as an input because it directly
determines the target label (data leakage).

The trained model and encoders are loaded from the ``models/`` directory.
"""

from __future__ import annotations

import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd

# Features used for prediction (must match model training exactly).
FEATURE_COLUMNS: list[str] = [
    "study_hours",
    "attendance_rate",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
    "internet_access",
]

TARGET_NAMES: list[str] = ["Fail", "Pass"]

# Default locations for model artifacts (relative to project root).
MODELS_DIR = "models"
MODEL_FILENAME = "best_model.pkl"
FEATURE_ENCODER_FILENAME = "feature_encoder.pkl"
TARGET_ENCODER_FILENAME = "target_encoder.pkl"


def _resolve_project_root() -> str:
    """Resolve the project root directory.

    Assumes this file lives at <root>/src/predict.py, so the root is one
    directory up from ``src``.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)


def _artifact_path(filename: str) -> str:
    return os.path.join(_resolve_project_root(), MODELS_DIR, filename)


def load_artifacts(model_filename: str = MODEL_FILENAME,
                   feature_encoder_filename: str = FEATURE_ENCODER_FILENAME,
                   target_encoder_filename: str = TARGET_ENCODER_FILENAME):
    """Load the trained model and encoders from disk.

    Returns:
        A tuple of (model, feature_encoder, target_encoder).
    """
    model_path = _artifact_path(model_filename)
    feature_encoder_path = _artifact_path(feature_encoder_filename)
    target_encoder_path = _artifact_path(target_encoder_filename)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Train and save a model before predicting."
        )

    model = joblib.load(model_path)

    feature_encoder = None
    if os.path.exists(feature_encoder_path):
        feature_encoder = joblib.load(feature_encoder_path)

    target_encoder = None
    if os.path.exists(target_encoder_path):
        target_encoder = joblib.load(target_encoder_path)

    return model, feature_encoder, target_encoder


def encode_internet_access(value: str,
                           feature_encoder=None) -> int:
    """Encode the ``internet_access`` categorical value to numeric.

    When a fitted ``feature_encoder`` is available it is used to guarantee
    consistency with training. Otherwise a documented fallback mapping is
    applied: ``Yes`` -> 1, ``No`` -> 0.

    Args:
        value: The raw ``internet_access`` value ("Yes" or "No").
        feature_encoder: Optional fitted LabelEncoder from training.

    Returns:
        Encoded integer value.
    """
    value = str(value).strip()
    if feature_encoder is not None:
        try:
            return int(feature_encoder.transform([value])[0])
        except ValueError:
            # Unseen category: fall back to the documented mapping.
            pass
    mapping = {"Yes": 1, "No": 0}
    if value not in mapping:
        raise ValueError(
            f"Invalid internet_access value: '{value}'. Expected 'Yes' or 'No'."
        )
    return mapping[value]


def build_feature_row(study_hours: float,
                      attendance_rate: float,
                      previous_score: float,
                      assignments_completed: int,
                      sleep_hours: float,
                      internet_access: str,
                      feature_encoder=None) -> np.ndarray:
    """Build a single feature row matching the training feature order.

    Args:
        study_hours: Average hours spent studying per day.
        attendance_rate: Percentage of classes attended.
        previous_score: Score from the previous term/exam.
        assignments_completed: Number of assignments completed out of 10.
        sleep_hours: Average hours of sleep per night.
        internet_access: Whether the student has internet access ("Yes"/"No").
        feature_encoder: Optional fitted encoder for categorical features.

    Returns:
        A 1-D numpy array with the feature values in training order.
    """
    internet_encoded = encode_internet_access(internet_access, feature_encoder)
    row = np.array([
        float(study_hours),
        float(attendance_rate),
        float(previous_score),
        int(assignments_completed),
        float(sleep_hours),
        float(internet_encoded),
    ], dtype=float)
    return row.reshape(1, -1)


def predict_performance(study_hours: float,
                        attendance_rate: float,
                        previous_score: float,
                        assignments_completed: int,
                        sleep_hours: float,
                        internet_access: str,
                        model=None,
                        feature_encoder=None,
                        target_encoder=None) -> dict:
    """Predict student performance from input features.

    Args:
        study_hours: Average hours spent studying per day.
        attendance_rate: Percentage of classes attended.
        previous_score: Score from the previous term/exam.
        assignments_completed: Number of assignments completed out of 10.
        sleep_hours: Average hours of sleep per night.
        internet_access: Whether the student has internet access ("Yes"/"No").
        model: Optional pre-loaded fitted model pipeline.
        feature_encoder: Optional fitted feature encoder.
        target_encoder: Optional fitted target encoder.

    Returns:
        A dictionary with the predicted performance, confidence, and a
        disclaimer that the result is an estimate, not a guarantee.
    """
    # Load artifacts if not provided.
    if model is None or feature_encoder is None or target_encoder is None:
        loaded_model, loaded_fe, loaded_te = load_artifacts()
        if model is None:
            model = loaded_model
        if feature_encoder is None:
            feature_encoder = loaded_fe
        if target_encoder is None:
            target_encoder = loaded_te

    X = build_feature_row(
        study_hours=study_hours,
        attendance_rate=attendance_rate,
        previous_score=previous_score,
        assignments_completed=assignments_completed,
        sleep_hours=sleep_hours,
        internet_access=internet_access,
        feature_encoder=feature_encoder,
    )

    # Predicted class label (encoded 0/1).
    pred_encoded = int(model.predict(X)[0])

    # Decode to human-readable label.
    if target_encoder is not None:
        try:
            prediction = str(target_encoder.inverse_transform([pred_encoded])[0])
        except ValueError:
            prediction = TARGET_NAMES[pred_encoded]
    else:
        prediction = TARGET_NAMES[pred_encoded]

    # Confidence from predicted class probability, where supported.
    confidence = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)[0]
            confidence = float(np.max(proba))
        except Exception:
            confidence = None

    return {
        "predicted_performance": prediction,
        "confidence": confidence,
        "confidence_percentage": (round(confidence * 100, 2)
                                  if confidence is not None else None),
        "input_features": {
            "study_hours": study_hours,
            "attendance_rate": attendance_rate,
            "previous_score": previous_score,
            "assignments_completed": assignments_completed,
            "sleep_hours": sleep_hours,
            "internet_access": internet_access,
        },
        "disclaimer": (
            "This prediction is an estimate based on a statistical model "
            "trained on synthetic data. It is not a guarantee of actual "
            "academic performance and should not be used as the sole basis "
            "for decisions about a student."
        ),
    }


def predict_from_dict(inputs: dict,
                      model=None,
                      feature_encoder=None,
                      target_encoder=None) -> dict:
    """Predict performance from a dictionary of input features.

    Args:
        inputs: Dictionary with keys matching FEATURE_COLUMNS.
        model: Optional pre-loaded fitted model pipeline.
        feature_encoder: Optional fitted feature encoder.
        target_encoder: Optional fitted target encoder.

    Returns:
        Prediction dictionary (see predict_performance).
    """
    return predict_performance(
        study_hours=inputs["study_hours"],
        attendance_rate=inputs["attendance_rate"],
        previous_score=inputs["previous_score"],
        assignments_completed=inputs["assignments_completed"],
        sleep_hours=inputs["sleep_hours"],
        internet_access=inputs["internet_access"],
        model=model,
        feature_encoder=feature_encoder,
        target_encoder=target_encoder,
    )


def interactive_predict() -> None:
    """Prompt the user for input and print the prediction (CLI helper)."""
    print("=" * 60)
    print("STUDENT PERFORMANCE PREDICTION")
    print("=" * 60)
    print("Enter the following academic and attendance information:\n")

    try:
        study_hours = float(input("Study hours per day (e.g. 5.5): "))
        attendance_rate = float(input("Attendance rate in % (e.g. 85): "))
        previous_score = float(input("Previous score out of 100 (e.g. 70): "))
        assignments_completed = int(input("Assignments completed out of 10 (e.g. 7): "))
        sleep_hours = float(input("Sleep hours per night (e.g. 7): "))
        internet_access = input("Internet access at home? (Yes/No): ").strip()
    except (ValueError, EOFError) as exc:
        print(f"\nInvalid input: {exc}")
        return

    try:
        result = predict_performance(
            study_hours=study_hours,
            attendance_rate=attendance_rate,
            previous_score=previous_score,
            assignments_completed=assignments_completed,
            sleep_hours=sleep_hours,
            internet_access=internet_access,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"\nPrediction failed: {exc}")
        return

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Predicted performance: {result['predicted_performance']}")
    if result["confidence"] is not None:
        print(f"Confidence: {result['confidence_percentage']}%")
    else:
        print("Confidence: not supported by this model")
    print(f"\n{result['disclaimer']}")
    print("=" * 60)
