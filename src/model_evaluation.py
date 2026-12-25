"""Model evaluation module.

Evaluates trained models and generates performance reports.

Computes accuracy, precision, recall, F1-score, confusion matrix, and
classification report using actual model predictions on the testing data.
No results are hardcoded or invented.
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

# Directory for saving evaluation figures.
FIGURES_DIR = "reports/figures"


def evaluate_model(model,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   target_names: Optional[list] = None) -> dict:
    """Evaluate a trained model on test data.

    All metrics are computed from actual predictions on the held-out test
    set. Nothing is hardcoded.

    Args:
        model: A fitted scikit-learn estimator/pipeline.
        X_test: Test feature matrix.
        y_test: Test target vector (true labels).
        target_names: Optional list of class names for the report.

    Returns:
        A dictionary of evaluation metrics including accuracy, precision,
        recall, f1-score, confusion matrix, and classification report.
    """
    if target_names is None:
        target_names = ["Fail", "Pass"]

    y_pred = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=target_names,
                                   zero_division=0, output_dict=True)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "y_true": y_test,
    }


def evaluate_all_models(models: dict,
                        X_test: np.ndarray,
                        y_test: np.ndarray,
                        target_names: Optional[list] = None) -> dict:
    """Evaluate multiple models and return a comparison dictionary.

    Args:
        models: Dictionary mapping model name to fitted pipeline.
        X_test: Test feature matrix.
        y_test: Test target vector.
        target_names: Optional list of class names.

    Returns:
        A dictionary mapping model name to its metrics dictionary.
    """
    results: dict = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_test, y_test,
                                       target_names=target_names)
    return results


def select_best_model(results: dict,
                      metric: str = "f1_score") -> str:
    """Select the best-performing model based on a metric.

    Args:
        results: Dictionary of model evaluation results (from evaluate_all_models).
        metric: Metric to rank by (default: 'f1_score').

    Returns:
        The name of the best-performing model.
    """
    best_name = None
    best_value = -1.0
    for name, metrics in results.items():
        value = metrics.get(metric, 0.0)
        if value > best_value:
            best_value = value
            best_name = name
    return best_name


def print_evaluation(results: dict) -> None:
    """Print a readable summary of evaluation results for all models."""
    print("=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"\n--- {name} ---")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1-score : {metrics['f1_score']:.4f}")
        print(f"  Confusion matrix:\n{metrics['confusion_matrix']}")
    print()


def plot_confusion_matrix(cm: np.ndarray,
                          model_name: str,
                          target_names: Optional[list] = None) -> str:
    """Plot and save a confusion matrix heatmap.

    Args:
        cm: Confusion matrix array.
        model_name: Name of the model (used in title and filename).
        target_names: Optional list of class names.

    Returns:
        Absolute path to the saved figure.
    """
    if target_names is None:
        target_names = ["Fail", "Pass"]

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names, ax=ax)
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    figures_dir = os.path.abspath(FIGURES_DIR)
    os.makedirs(figures_dir, exist_ok=True)
    safe_name = model_name.replace(" ", "_").lower()
    path = os.path.join(figures_dir, f"confusion_matrix_{safe_name}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metrics_comparison(results: dict) -> str:
    """Plot a grouped bar chart comparing accuracy, precision, recall, F1 across models.

    Args:
        results: Dictionary of model evaluation results.

    Returns:
        Absolute path to the saved figure.
    """
    model_names = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    values = {m: [results[name][m] for name in model_names] for m in metrics}

    x = np.arange(len(model_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, metric in enumerate(metrics):
        offset = (i - 1.5) * width
        ax.bar(x + offset, values[metric], width, label=metric.replace("_", " ").title())

    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    figures_dir = os.path.abspath(FIGURES_DIR)
    os.makedirs(figures_dir, exist_ok=True)
    path = os.path.join(figures_dir, "model_comparison.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
