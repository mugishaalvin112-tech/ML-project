# Student Performance Prediction System

## Project Description

The Student Performance Prediction System is a machine learning project designed to predict student academic performance based on various student-related features such as study hours, attendance, parental support, previous grades, and demographic factors. The project provides a complete, beginner-friendly structure for data generation, preprocessing, visualization, model training, and evaluation.

## Main Objective

The main objective of this project is to build a predictive model that can estimate student performance outcomes, helping educators and institutions identify students who may need additional support and intervene early.

## Technologies Used

- **Language:** Python 3.12
- **Data Processing:** pandas, numpy
- **Data Visualization:** matplotlib, seaborn, plotly
- **Machine Learning:** scikit-learn, scipy, joblib, imbalanced-learn
- **Development & Notebooks:** jupyter, notebook, ipykernel, openpyxl
- **Utilities:** tqdm

## Installation Instructions

1. Clone or download this repository.
2. Open the project folder in VS Code.
3. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

4. Upgrade pip:

   ```powershell
   python -m pip install --upgrade pip
   ```

5. Install the required dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## How to Activate the Virtual Environment

From the project root directory, run:

```powershell
.venv\Scripts\Activate.ps1
```

You should see `( .venv )` prefixed in your terminal prompt, indicating the virtual environment is active.

To deactivate the virtual environment, run:

```powershell
deactivate
```

## How to Launch Jupyter Notebook

1. Ensure the virtual environment is activated.
2. Launch Jupyter Notebook:

   ```powershell
   jupyter notebook
   ```

3. In the Jupyter interface, select the `student-performance` kernel (registered during environment setup) to run notebooks with the project dependencies.

## Project Structure

```
Student-Performance-Prediction/
├── .venv/                 # Virtual environment
├── data/
│   ├── raw/               # Raw input datasets
│   └── processed/         # Cleaned/processed datasets
├── notebooks/             # Jupyter notebooks
├── src/                   # Source code modules
│   ├── __init__.py
│   ├── data_generator.py
│   ├── data_preprocessing.py
│   ├── visualization.py
│   ├── model_training.py
│   └── model_evaluation.py
├── models/                # Trained model files (.pkl)
├── reports/
│   └── figures/           # Saved plots and figures
├── app/                   # Application code (future use)
├── main.py                # Entry point
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
└── .gitignore             # Git ignore rules
```

## Status

Environment setup complete. Dataset creation and machine learning model development are pending approval.
