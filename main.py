"""Student Performance Prediction System - Entry point.

Run this script to execute the full machine learning pipeline:
dataset generation -> exploratory visualization -> preprocessing ->
model training -> model evaluation -> saving the best model.

Example usage:
    python main.py
"""

from __future__ import annotations

import os
import sys

import joblib

# Ensure the project root is on the import path so the ``src`` package can be
# imported regardless of the current working directory.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import data_generator, data_preprocessing, model_training, \
    model_evaluation, visualization, predict


DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "students.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


def ensure_dataset() -> str:
    """Generate the dataset if it does not already exist.

    Returns:
        Path to the dataset CSV file.
    """
    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Generating synthetic dataset...")
        saved = data_generator.generate_and_save(
            n_samples=150, random_state=42, path=DATA_PATH
        )
        print(f"Dataset saved to: {saved}")
    else:
        print(f"Dataset already exists at: {DATA_PATH}")
    return DATA_PATH


def run_visualization(df) -> None:
    """Generate and save all exploratory visualizations."""
    print("\nGenerating exploratory visualizations...")
    paths = visualization.generate_all_visualizations(df)
    for path in paths:
        print(f"  Saved: {path}")


def train_and_evaluate(preprocessed: dict) -> tuple:
    """Train, evaluate, and select the best model.

    Returns:
        A tuple of (best_model, best_name, results).
    """
    X_train = preprocessed["X_train"]
    X_test = preprocessed["X_test"]
    y_train = preprocessed["y_train"]
    y_test = preprocessed["y_test"]

    print("\nTraining classification models...")
    models = model_training.train_all_models(X_train, y_train)
    for name in models:
        print(f"  Trained: {name}")

    print("\nEvaluating models on test data...")
    results = model_evaluation.evaluate_all_models(
        models, X_test, y_test, target_names=["Fail", "Pass"]
    )
    model_evaluation.print_evaluation(results)

    best_name = model_evaluation.select_best_model(results, metric="f1_score")
    best_model = models[best_name]
    print(f"\nBest-performing model (by F1-score): {best_name}")

    # Save evaluation figures.
    for name, metrics in results.items():
        model_evaluation.plot_confusion_matrix(
            metrics["confusion_matrix"], name, target_names=["Fail", "Pass"]
        )
    model_evaluation.plot_metrics_comparison(results)
    print("Saved confusion matrices and model comparison chart to reports/figures/")

    return best_model, best_name, results


def save_artifacts(best_model, best_name, preprocessed) -> None:
    """Save the best model and encoders to the models/ directory."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    model_training.save_model(best_model, model_path)
    print(f"\nSaved best model ({best_name}) to: {model_path}")

    feature_encoder = preprocessed["feature_encoder"]
    target_encoder = preprocessed["target_encoder"]

    fe_path = os.path.join(MODELS_DIR, "feature_encoder.pkl")
    joblib.dump(feature_encoder, fe_path)
    print(f"Saved feature encoder to: {fe_path}")

    te_path = os.path.join(MODELS_DIR, "target_encoder.pkl")
    joblib.dump(target_encoder, te_path)
    print(f"Saved target encoder to: {te_path}")


def run_prediction_example() -> None:
    """Run a demonstration prediction using the saved model."""
    print("\n" + "=" * 60)
    print("PREDICTION DEMONSTRATION")
    print("=" * 60)

    example = {
        "study_hours": 7.0,
        "attendance_rate": 85.0,
        "previous_score": 70.0,
        "assignments_completed": 7,
        "sleep_hours": 7.0,
        "internet_access": "Yes",
    }
    try:
        result = predict.predict_from_dict(example)
        print(f"Input features: {result['input_features']}")
        print(f"Predicted performance: {result['predicted_performance']}")
        if result["confidence"] is not None:
            print(f"Confidence: {result['confidence_percentage']}%")
        print(f"\nNote: {result['disclaimer']}")
    except Exception as exc:  # noqa: BLE001
        print(f"Prediction demonstration skipped: {exc}")
    print("=" * 60)


def main() -> None:
    """Main entry point for the application."""
    print("Student Performance Prediction System")
    print("=" * 60)

    # Phase 2/3: Dataset.
    data_path = ensure_dataset()

    # Load and inspect.
    df = data_preprocessing.load_dataset(data_path)

    # Phase 4: Exploratory visualization.
    run_visualization(df)

    # Phase 3: Preprocessing (load, encode, split).
    print("\nRunning data preprocessing...")
    preprocessed = data_preprocessing.preprocess_pipeline(data_path)

    # Phase 5/6: Train, evaluate, select best.
    best_model, best_name, results = train_and_evaluate(preprocessed)

    # Save artifacts for prediction.
    save_artifacts(best_model, best_name, preprocessed)

    # Phase 7: Prediction demonstration.
    run_prediction_example()

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
