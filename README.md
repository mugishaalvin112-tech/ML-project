# Student Performance Prediction System

A simple, beginner-friendly machine learning project that predicts whether a
student is likely to PASS or FAIL using academic and attendance information.

This project was built for an L5 Software Development (SOD) Vacation Innovation
Challenge. It uses only simple Python code that is easy to read, understand,
modify, and explain to a teacher.

## Important Notice About the Data

The dataset used in this project is **synthetic** and generated for
**educational demonstration purposes only**. It is **not real student evidence**
and should not be treated as actual academic data. No student names or
identification numbers are included as model features.

## Technologies Used

- **Language:** Python 3
- **Data Processing:** pandas, NumPy
- **Data Visualization:** Matplotlib
- **Machine Learning:** scikit-learn
- **Development Environment:** Jupyter Notebook (or Google Colab)

## Project Structure

```
Student-Performance-Prediction/
├── data/
│   └── students.csv            # Student dataset (synthetic, 150 records)
├── data_dictionary.md          # Data dictionary explaining every column
├── notebooks/
│   └── Student_Performance_Prediction.ipynb   # Jupyter notebook (16 sections)
├── screenshots/                # Screenshots for the report (capture these)
├── reports/
│   └── technical_report_structure.md   # Structure for the 3-5 page report
├── README.md                   # This file
└── requirements.txt            # Python dependencies
```

## How to Run

1. Open the project folder in VS Code (or your preferred editor).
2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

3. Install the required dependencies:

```powershell
pip install -r requirements.txt
```

4. Launch Jupyter Notebook:

```powershell
jupyter notebook
```

5. Open `notebooks/Student_Performance_Prediction.ipynb` and run the cells
   from top to bottom.

## Notebook Sections

The notebook is divided into 16 sections:

1. Project Title and Introduction
2. Research Questions (write your own answers)
3. Dataset Collection
4. Data Dictionary
5. Importing Libraries
6. Loading the Dataset
7. Data Inspection
8. Data Preprocessing
9. Basic Statistical Analysis
10. Data Visualization
11. Model Development
12. Model Training
13. Model Prediction
14. Model Evaluation
15. Limitations (write your own)
16. Conclusion (write your own)

Every code block has a Markdown explanation before it. Sections 2, 10,
15, and 16 include spaces for you to write your own answers and interpretations.

## Dataset

The dataset (`data/students.csv`) contains 150 fictional student records with
these columns: `attendance_rate`, `study_hours`, `previous_score`,
`assignment_completion`, `class_participation`, and `final_result` (Pass/Fail).

## Model Results (actual, from running the notebook)

- Accuracy: 0.60
- Confusion matrix: [[7, 6], [6, 11]]
- Precision (Fail class): 0.54
- Recall (Fail class): 0.54

## Screenshots to Capture

Capture these four screenshots from the running notebook:

1. **Data cleaning** — Section 8 output (missing values, duplicates check)
2. **One visualization** — any chart from Section 10
3. **Model training** — Section 12 output (training/testing record counts)
4. **Evaluation results** — Section 14 output (accuracy, confusion matrix, precision, recall)

## Limitations

- The dataset is relatively small and synthetic.
- Some important factors affecting performance are not included.
- The dataset may not represent every school or student.

This project is for educational purposes only.
