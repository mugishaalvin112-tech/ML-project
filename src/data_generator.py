"""Student data generator module.

Responsible for creating synthetic student performance datasets used
for training and evaluation purposes.

The dataset is purely synthetic and generated for educational purposes
only. It is NOT real student evidence and should not be treated as such.

The target variable ``performance`` is derived from a rule-based scoring
model using ``final_score`` with a documented passing threshold of 50 out
of 100. ``final_score`` must never be used as a model input because it
directly determines the target label (data leakage).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

# Documented passing threshold for final_score (out of 100).
PASSING_THRESHOLD: float = 50.0

# Feature columns used for model training (excludes final_score to avoid
# data leakage, and excludes the target performance).
MODEL_FEATURE_COLUMNS: list[str] = [
    "study_hours",
    "attendance_rate",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
    "internet_access",
]

# All columns present in the saved CSV (includes final_score for reference
# and exploration, but not for modeling).
ALL_COLUMNS: list[str] = MODEL_FEATURE_COLUMNS + ["final_score", "performance"]


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def generate_student_data(n_samples: int = 150, random_state: Optional[int] = 42) -> pd.DataFrame:
    """Generate a synthetic student performance dataset.

    The generator creates realistic relationships between academic and
    behavioral features and a derived target label. Students with higher
    study hours, attendance, previous scores, and assignment completion are
    more likely to pass, while the relationship is probabilistic rather than
    deterministic so the learning problem remains non-trivial.

    Args:
        n_samples: Number of student records to generate.
        random_state: Seed for the random number generator so results are
            reproducible.

    Returns:
        A pandas DataFrame containing student features and target labels.
    """
    rng = np.random.default_rng(random_state)

    n = int(n_samples)

    # --- Numerical features ---
    # study_hours: average hours spent studying per day (0.5 - 10)
    study_hours = rng.normal(loc=5.5, scale=2.0, size=n)
    study_hours = np.clip(study_hours, 0.5, 10.0).round(1)

    # attendance_rate: percentage of classes attended (40 - 100)
    attendance_rate = rng.normal(loc=75, scale=15, size=n)
    attendance_rate = np.clip(attendance_rate, 40, 100).round(1)

    # previous_score: score from the previous term/exam (0 - 100)
    previous_score = rng.normal(loc=60, scale=25, size=n)
    previous_score = np.clip(previous_score, 0, 100).round(1)

    # assignments_completed: number of assignments completed out of 10 (0 - 10)
    assignments_completed = rng.integers(0, 11, size=n)

    # sleep_hours: average hours of sleep per night (4 - 10)
    sleep_hours = rng.normal(loc=7, scale=1.5, size=n)
    sleep_hours = np.clip(sleep_hours, 4, 10).round(1)

    # internet_access: whether the student has internet access at home
    internet_access = rng.choice(["Yes", "No"], size=n, p=[0.65, 0.35])

    # --- Derive final_score from features with a realistic relationship ---
    # A weighted combination of the academic/behavioral factors produces the
    # final exam score. Noise is added so the relationship is probabilistic.
    base_score = (
        0.25 * study_hours * 5.0          # study hours contribute up to ~25 pts
        + 0.30 * attendance_rate * 0.6    # attendance contributes up to ~18 pts
        + 0.30 * previous_score * 0.5     # previous score contributes up to ~15 pts
        + 0.10 * assignments_completed * 3.0  # assignments contribute up to ~3 pts
        + 0.05 * sleep_hours * 5.0        # sleep contributes up to ~2.5 pts
    )
    # Bonus for internet access
    internet_bonus = np.where(internet_access == "Yes", 3.0, -2.0)
    noise = rng.normal(loc=0.0, scale=8.0, size=n)

    final_score = base_score + internet_bonus + noise
    final_score = np.clip(final_score, 0, 100).round(1)

    # --- Target variable: performance (Pass/Fail) ---
    # Documented rule: pass if final_score >= PASSING_THRESHOLD (50/100).
    performance = np.where(final_score >= PASSING_THRESHOLD, "Pass", "Fail")

    df = pd.DataFrame({
        "study_hours": study_hours,
        "attendance_rate": attendance_rate,
        "previous_score": previous_score,
        "assignments_completed": assignments_completed,
        "sleep_hours": sleep_hours,
        "internet_access": internet_access,
        "final_score": final_score,
        "performance": performance,
    }, columns=ALL_COLUMNS)

    return df


def save_dataset(df: pd.DataFrame, path: str) -> str:
    """Save a DataFrame to a CSV file, creating parent directories if needed.

    Args:
        df: DataFrame to save.
        path: Destination file path.

    Returns:
        The absolute path to the saved file.
    """
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    df.to_csv(abs_path, index=False)
    return abs_path


def generate_and_save(n_samples: int = 150,
                      random_state: Optional[int] = 42,
                      path: str = "data/raw/students.csv") -> str:
    """Generate a synthetic dataset and save it to CSV.

    Convenience wrapper that generates data and persists it.

    Args:
        n_samples: Number of student records to generate.
        random_state: Seed for reproducibility.
        path: Destination CSV file path.

    Returns:
        The absolute path to the saved file.
    """
    df = generate_student_data(n_samples=n_samples, random_state=random_state)
    return save_dataset(df, path)
