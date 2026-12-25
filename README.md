# Student Performance Prediction System

## Project Description

The Student Performance Prediction System is a complete, reproducible machine
learning project designed to predict student academic performance (Pass or
Fail) based on academic and attendance information such as study hours,
attendance rate, previous score, assignments completed, sleep hours, and
internet access. The system helps educators and institutions identify students
who may need additional support and intervene early.

This project covers the full machine learning lifecycle: synthetic dataset
generation, data inspection and preprocessing, exploratory visualization,
model training and comparison, model evaluation, saved-model prediction, and
a presentation-ready Jupyter notebook.

## Important Notice About the Data

The dataset used in this project is **synthetic** and generated for
**educational demonstration purposes only**. It is **not real student
evidence** and should not be treated as actual academic data. No student
names or identification numbers are included.

## Technologies Used

- **Language:** Python 3.12
- **Data Processing:** pandas, numpy
- **Data Visualization:** matplotlib, seaborn
- **Machine Learning:** scikit-learn, joblib
- **Development & Notebooks:** jupyter, nbconvert

## Installation Instructions

1. Open the project folder in VS Code (or your preferred editor).

2. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Upgrade pip:

   ```powershell
   python -m pip install --upgrade pip
   ```

4. Install the required dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## How to Run the Project

### Option 1: Run the full pipeline (recommended)

From the project root directory, with the virtual environment activated:

```powershell
python main.py
```

This executes the complete workflow:
1. Verifies/creates the dataset (`data/raw/students.csv`).
2. Generates exploratory visualizations (`reports/figures/`).
3. Loads, inspects, encodes, and splits the data.
4. Trains Logistic Regression, Decision Tree, and Random Forest models.
5. Evaluates and compares the models on held-out test data.
6. Saves the best model and encoders to `models/`.
7. Runs a prediction demonstration.

### Option 2: Run the Jupyter notebook

1. Ensure the virtual environment is activated.
2. Launch Jupyter Notebook:

   ```powershell
   jupyter notebook
   ```

3. Open `notebooks/student_performance.ipynb` and run all cells from top to
   bottom. The notebook contains all 13 sections and is suitable for academic
   presentation.

### Option 3: Use the prediction module directly

```powershell
python -m src.predict
```

This launches an interactive prompt where you can enter a student's details
and receive a predicted performance (Pass/Fail) with a confidence estimate.

## Methodology

### Dataset

- 150 synthetic student records saved to `data/raw/students.csv`.
- Columns: `study_hours`, `attendance_rate`, `previous_score`,
  `assignments_completed`, `sleep_hours`, `internet_access`, `final_score`,
  `performance`.
- Target variable: `performance` (Pass/Fail).
- **Passing threshold:** `final_score >= 50` out of 100 (documented
  assumption).
- **Data leakage prevention:** `final_score` directly determines the target
  label, so it is **excluded** from the model feature matrix and is never used
  as a model input.
- No missing values and no duplicate records in the dataset.

### Preprocessing

- Categorical variable `internet_access` (Yes/No) is label-encoded to 0/1.
- Target `performance` (Pass/Fail) is encoded to numeric labels (Fail=0, Pass=1).
- Feature matrix `X` uses six features:
  `study_hours`, `attendance_rate`, `previous_score`,
  `assignments_completed`, `sleep_hours`, `internet_access`.
- Stratified train/test split (80/20) with a fixed `random_state` so results
  are reproducible and class distribution is preserved.

### Models Compared

- Logistic Regression (with StandardScaler in a Pipeline)
- Decision Tree Classifier
- Random Forest Classifier

All models are wrapped in scikit-learn Pipelines to prevent data leakage and
ensure consistent inference. The best model is selected by **F1-score** (not
accuracy alone) because the classes are imbalanced.

### Evaluation Metrics

Accuracy, precision, recall, F1-score, confusion matrix, and classification
report are all computed from actual model predictions on the held-out test
data. Nothing is hardcoded or invented.

## Project Structure

```
Student-Performance-Prediction/
├── .venv/                 # Virtual environment (created locally)
├── data/
│   ├── raw/
│   │   └── students.csv   # Synthetic dataset (150 records)
│   └── processed/         # (reserved for processed datasets)
├── models/
│   ├── best_model.pkl     # Trained best model pipeline
│   ├── feature_encoder.pkl# Fitted categorical feature encoder
│   └── target_encoder.pkl # Fitted target label encoder
├── notebooks/
│   └── student_performance.ipynb   # Presentation-ready Jupyter notebook
├── reports/
│   └── figures/           # Saved EDA and evaluation charts
├── src/
│   ├── __init__.py        # Package marker
│   ├── data_generator.py  # Synthetic dataset generation
│   ├── data_preprocessing.py # Loading, cleaning, encoding, splitting
│   ├── visualization.py   # Exploratory data visualization
│   ├── model_training.py  # Model training pipelines
│   ├── model_evaluation.py # Metrics, confusion matrix, comparison charts
│   └── predict.py         # Prediction module (CLI + API)
├── app/                   # Reserved for future application code
├── main.py                # Entry point (runs the full pipeline)
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
└── .gitignore             # Git ignore rules
```

## Results (from a representative run)

| Model | Accuracy | Precision | Recall | F1-score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.9000 | 0.9565 | 0.9167 | 0.9362 |
| Random Forest | 0.8333 | 0.8800 | 0.9167 | 0.8980 |
| Decision Tree | 0.6667 | 0.7917 | 0.7917 | 0.7917 |

Logistic Regression was selected as the best-performing model (by F1-score).

*Note: Exact metrics may vary slightly because the dataset is regenerated
with a fixed random seed; the ranking is stable.*

## Limitations

- The dataset is synthetic and small (150 records); results may not generalize
  to real students.
- Only six features are used; other factors (motivation, health, teaching
  quality, parental support) are not captured.
- The passing threshold (50/100) is a documented assumption, not a universal
  standard.
- Model predictions are estimates, not guarantees of actual academic
  performance.

## License

This project is for educational purposes only.
